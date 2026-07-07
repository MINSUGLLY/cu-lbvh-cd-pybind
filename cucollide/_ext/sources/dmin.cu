// Per-primitive min-distance accumulation for OGC trust-region bounds.
//
// Inputs are candidate pairs from broadphase (PT or EE). Each pair contributes
// its exact PT/EE squared distance, taken as min via atomicMin into per-cloth
// primitive scalar buffers. Cloth-side only (collider is kinematic — we don't
// need to bound its motion).
//
// Outputs are *unsigned distances* (sqrt of d²), capped at the search radius
// passed at allocation time. A primitive that received no candidate pair keeps
// its initial value (= search radius, sentinel).
//
// Kernels:
//   k_pt_dmin: per-pair PT distance; atomicMin into dmin_v_g[cloth_v]
//              (and dmin_f_c[collider_f] but we discard — collider kinematic)
//   k_ee_dmin: per-pair EE distance; atomicMin into dmin_eg[cloth_e]
//              (and dmin_ec[collider_e] but discarded — kinematic)

#include <torch/extension.h>
#include <cuda_runtime.h>
#include "cuda_common.cuh"
#include "distance.cuh"

namespace cuda_sim {

namespace {

// atomicMin on float via int reinterpret + CAS. Standard idiom; assumes IEEE-754
// non-negative floats (so int order matches float order).
__device__ __forceinline__ void atomicMinFloat(float* addr, float val) {
    int* addr_as_i = reinterpret_cast<int*>(addr);
    int old = *addr_as_i;
    int assumed;
    do {
        assumed = old;
        float old_f = __int_as_float(assumed);
        if (val >= old_f) return;  // Existing value already <= val.
        old = atomicCAS(addr_as_i, assumed, __float_as_int(val));
    } while (assumed != old);
}

__global__ void k_pt_dmin(
    int num_pairs,
    const Scalar* __restrict__ garment_pos,    // [N_g, 3]
    const Scalar* __restrict__ collider_pos,   // [V_c, 3]
    const int* __restrict__ collider_faces,    // [F_c, 3]
    const int* __restrict__ pairs,             // [M, 2] (cloth_v, collider_f)
    float* __restrict__ dmin_v)                // [N_g] cloth-side per-vertex min
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_pairs) return;

    int v = pairs[idx * 2 + 0];
    int f = pairs[idx * 2 + 1];

    Vec3 p(&garment_pos[v * 3]);
    int t0 = collider_faces[f * 3 + 0];
    int t1 = collider_faces[f * 3 + 1];
    int t2 = collider_faces[f * 3 + 2];
    Vec3 a(&collider_pos[t0 * 3]);
    Vec3 b(&collider_pos[t1 * 3]);
    Vec3 c(&collider_pos[t2 * 3]);

    PointTriangleDistanceType dtype = point_triangle_distance_type(p, a, b, c);
    Scalar d2 = point_triangle_distance(p, a, b, c, dtype);
    if (!((float)d2 >= 0.0f)) return;  // skip NaN: fmaxf(NaN,0)=0 would win atomicMin
    float d = sqrtf(fmaxf((float)d2, 0.0f));

    atomicMinFloat(&dmin_v[v], d);
}

__global__ void k_ee_dmin(
    int num_pairs,
    const Scalar* __restrict__ garment_pos,    // [N_g, 3]
    const int* __restrict__ garment_edges,     // [E_g, 2]
    const Scalar* __restrict__ collider_pos,   // [V_c, 3]
    const int* __restrict__ collider_edges,    // [E_c, 2]
    const int* __restrict__ pairs,             // [M, 2] (g_edge, c_edge)
    float* __restrict__ dmin_eg)               // [E_g] cloth-side per-edge min
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_pairs) return;

    int eg = pairs[idx * 2 + 0];
    int ec = pairs[idx * 2 + 1];

    int a0 = garment_edges[eg * 2 + 0];
    int a1 = garment_edges[eg * 2 + 1];
    int b0 = collider_edges[ec * 2 + 0];
    int b1 = collider_edges[ec * 2 + 1];

    Vec3 ea0(&garment_pos[a0 * 3]);
    Vec3 ea1(&garment_pos[a1 * 3]);
    Vec3 eb0(&collider_pos[b0 * 3]);
    Vec3 eb1(&collider_pos[b1 * 3]);

    EdgeEdgeDistanceType dtype = edge_edge_distance_type(ea0, ea1, eb0, eb1);
    Scalar d2 = edge_edge_distance(ea0, ea1, eb0, eb1, dtype);
    if (!((float)d2 >= 0.0f)) return;  // skip NaN: fmaxf(NaN,0)=0 would win atomicMin
    float d = sqrtf(fmaxf((float)d2, 0.0f));

    atomicMinFloat(&dmin_eg[eg], d);
}

// Cloth-face-side PT dmin: pairs come from querying collider VERTICES against
// the cloth-face BVH. Each pair (collider_v, cloth_f) updates dmin_t[cloth_f]
// only (collider_v's dmin already covered by the standard PT pass with cloth
// vertices querying collider faces).
__global__ void k_pt_dmin_face_side(
    int num_pairs,
    const Scalar* __restrict__ collider_pos,   // [V_c, 3] — query points
    const Scalar* __restrict__ cloth_pos,      // [N_g, 3] — face vert positions
    const int* __restrict__ cloth_faces,       // [F_g, 3]
    const int* __restrict__ pairs,             // [M, 2] (collider_v, cloth_f)
    float* __restrict__ dmin_t)                // [F_g]
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_pairs) return;

    int q = pairs[idx * 2 + 0];   // collider vertex
    int f = pairs[idx * 2 + 1];   // cloth face

    Vec3 p(&collider_pos[q * 3]);
    int t0 = cloth_faces[f * 3 + 0];
    int t1 = cloth_faces[f * 3 + 1];
    int t2 = cloth_faces[f * 3 + 2];
    Vec3 a(&cloth_pos[t0 * 3]);
    Vec3 b(&cloth_pos[t1 * 3]);
    Vec3 c(&cloth_pos[t2 * 3]);

    PointTriangleDistanceType dtype = point_triangle_distance_type(p, a, b, c);
    Scalar d2 = point_triangle_distance(p, a, b, c, dtype);
    if (!((float)d2 >= 0.0f)) return;  // skip NaN: fmaxf(NaN,0)=0 would win atomicMin
    float d = sqrtf(fmaxf((float)d2, 0.0f));

    atomicMinFloat(&dmin_t[f], d);
}

// Self-collision PT dmin: each pair (cloth_v, cloth_f) updates BOTH
//   dmin_v[cloth_v]  and
//   dmin_t[cloth_f]
// because both sides are dynamic.  Caller already filtered (v ∈ face) on Python.
__global__ void k_pt_dmin_self(
    int num_pairs,
    const Scalar* __restrict__ cloth_pos,
    const int* __restrict__ cloth_faces,
    const int* __restrict__ pairs,             // [M, 2] (cloth_v, cloth_f)
    float* __restrict__ dmin_v,                // [N]
    float* __restrict__ dmin_t)                // [F]
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_pairs) return;

    int v = pairs[idx * 2 + 0];
    int f = pairs[idx * 2 + 1];

    Vec3 p(&cloth_pos[v * 3]);
    int t0 = cloth_faces[f * 3 + 0];
    int t1 = cloth_faces[f * 3 + 1];
    int t2 = cloth_faces[f * 3 + 2];
    Vec3 a(&cloth_pos[t0 * 3]);
    Vec3 b(&cloth_pos[t1 * 3]);
    Vec3 c(&cloth_pos[t2 * 3]);

    PointTriangleDistanceType dtype = point_triangle_distance_type(p, a, b, c);
    Scalar d2 = point_triangle_distance(p, a, b, c, dtype);
    if (!((float)d2 >= 0.0f)) return;  // skip NaN: fmaxf(NaN,0)=0 would win atomicMin
    float d = sqrtf(fmaxf((float)d2, 0.0f));

    atomicMinFloat(&dmin_v[v], d);
    atomicMinFloat(&dmin_t[f], d);
}

__global__ void k_ee_dmin_self(
    int num_pairs,
    const Scalar* __restrict__ cloth_pos,
    const int* __restrict__ cloth_edges,
    const int* __restrict__ pairs,             // [M, 2] (edge_a, edge_b)
    float* __restrict__ dmin_e)                // [E]
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_pairs) return;

    int ea_id = pairs[idx * 2 + 0];
    int eb_id = pairs[idx * 2 + 1];

    int a0 = cloth_edges[ea_id * 2 + 0];
    int a1 = cloth_edges[ea_id * 2 + 1];
    int b0 = cloth_edges[eb_id * 2 + 0];
    int b1 = cloth_edges[eb_id * 2 + 1];

    Vec3 ea0(&cloth_pos[a0 * 3]);
    Vec3 ea1(&cloth_pos[a1 * 3]);
    Vec3 eb0(&cloth_pos[b0 * 3]);
    Vec3 eb1(&cloth_pos[b1 * 3]);

    EdgeEdgeDistanceType dtype = edge_edge_distance_type(ea0, ea1, eb0, eb1);
    Scalar d2 = edge_edge_distance(ea0, ea1, eb0, eb1, dtype);
    if (!((float)d2 >= 0.0f)) return;  // skip NaN: fmaxf(NaN,0)=0 would win atomicMin
    float d = sqrtf(fmaxf((float)d2, 0.0f));

    atomicMinFloat(&dmin_e[ea_id], d);
    atomicMinFloat(&dmin_e[eb_id], d);
}

}  // anonymous namespace

// ───────────────────────── Public C++ entries ─────────────────────────

torch::Tensor compute_pt_dmin(
    torch::Tensor garment_pos,
    torch::Tensor collider_pos,
    torch::Tensor collider_faces,
    torch::Tensor pairs,
    int num_garment_verts,
    float r_init)
{
    TORCH_CHECK(garment_pos.is_cuda() && collider_pos.is_cuda() && collider_faces.is_cuda()
                && pairs.is_cuda(),
                "all tensors must be CUDA");
    TORCH_CHECK(garment_pos.scalar_type() == torch::kFloat32, "garment_pos must be float32");
    TORCH_CHECK(collider_pos.scalar_type() == torch::kFloat32, "collider_pos must be float32");
    TORCH_CHECK(collider_faces.scalar_type() == torch::kInt32, "collider_faces must be int32");
    TORCH_CHECK(pairs.scalar_type() == torch::kInt32, "pairs must be int32");
    TORCH_CHECK(num_garment_verts > 0, "num_garment_verts must be > 0");

    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(garment_pos.device());
    auto dmin_v = torch::full({num_garment_verts}, r_init, opts);

    int M = static_cast<int>(pairs.size(0));
    if (M == 0) return dmin_v;

    int block = 128;
    int grid = (M + block - 1) / block;
    k_pt_dmin<<<grid, block>>>(
        M,
        garment_pos.data_ptr<Scalar>(),
        collider_pos.data_ptr<Scalar>(),
        collider_faces.data_ptr<int>(),
        pairs.data_ptr<int>(),
        dmin_v.data_ptr<float>());
    CHECK_KERNEL_ERROR();
    return dmin_v;
}

torch::Tensor compute_ee_dmin(
    torch::Tensor garment_pos,
    torch::Tensor garment_edges,
    torch::Tensor collider_pos,
    torch::Tensor collider_edges,
    torch::Tensor pairs,
    int num_garment_edges,
    float r_init)
{
    TORCH_CHECK(garment_pos.is_cuda() && garment_edges.is_cuda()
                && collider_pos.is_cuda() && collider_edges.is_cuda()
                && pairs.is_cuda(),
                "all tensors must be CUDA");
    TORCH_CHECK(garment_pos.scalar_type() == torch::kFloat32, "garment_pos must be float32");
    TORCH_CHECK(garment_edges.scalar_type() == torch::kInt32, "garment_edges must be int32");
    TORCH_CHECK(collider_pos.scalar_type() == torch::kFloat32, "collider_pos must be float32");
    TORCH_CHECK(collider_edges.scalar_type() == torch::kInt32, "collider_edges must be int32");
    TORCH_CHECK(pairs.scalar_type() == torch::kInt32, "pairs must be int32");
    TORCH_CHECK(num_garment_edges > 0, "num_garment_edges must be > 0");

    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(garment_pos.device());
    auto dmin_eg = torch::full({num_garment_edges}, r_init, opts);

    int M = static_cast<int>(pairs.size(0));
    if (M == 0) return dmin_eg;

    int block = 128;
    int grid = (M + block - 1) / block;
    k_ee_dmin<<<grid, block>>>(
        M,
        garment_pos.data_ptr<Scalar>(),
        garment_edges.data_ptr<int>(),
        collider_pos.data_ptr<Scalar>(),
        collider_edges.data_ptr<int>(),
        pairs.data_ptr<int>(),
        dmin_eg.data_ptr<float>());
    CHECK_KERNEL_ERROR();
    return dmin_eg;
}

torch::Tensor compute_pt_dmin_face_side(
    torch::Tensor collider_pos,
    torch::Tensor cloth_pos,
    torch::Tensor cloth_faces,
    torch::Tensor pairs,
    int num_cloth_faces,
    float r_init)
{
    TORCH_CHECK(collider_pos.is_cuda() && cloth_pos.is_cuda()
                && cloth_faces.is_cuda() && pairs.is_cuda(),
                "all tensors must be CUDA");
    TORCH_CHECK(collider_pos.scalar_type() == torch::kFloat32, "collider_pos must be float32");
    TORCH_CHECK(cloth_pos.scalar_type() == torch::kFloat32, "cloth_pos must be float32");
    TORCH_CHECK(cloth_faces.scalar_type() == torch::kInt32, "cloth_faces must be int32");
    TORCH_CHECK(pairs.scalar_type() == torch::kInt32, "pairs must be int32");
    TORCH_CHECK(num_cloth_faces > 0, "num_cloth_faces must be > 0");

    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(cloth_pos.device());
    auto dmin_t = torch::full({num_cloth_faces}, r_init, opts);

    int M = static_cast<int>(pairs.size(0));
    if (M == 0) return dmin_t;

    int block = 128;
    int grid = (M + block - 1) / block;
    k_pt_dmin_face_side<<<grid, block>>>(
        M,
        collider_pos.data_ptr<Scalar>(),
        cloth_pos.data_ptr<Scalar>(),
        cloth_faces.data_ptr<int>(),
        pairs.data_ptr<int>(),
        dmin_t.data_ptr<float>());
    CHECK_KERNEL_ERROR();
    return dmin_t;
}

std::tuple<torch::Tensor, torch::Tensor> compute_pt_dmin_self(
    torch::Tensor cloth_pos,
    torch::Tensor cloth_faces,
    torch::Tensor pairs,
    int num_cloth_verts,
    int num_cloth_faces,
    float r_init)
{
    TORCH_CHECK(cloth_pos.is_cuda() && cloth_faces.is_cuda() && pairs.is_cuda(),
                "all tensors must be CUDA");
    TORCH_CHECK(cloth_pos.scalar_type() == torch::kFloat32, "cloth_pos must be float32");
    TORCH_CHECK(cloth_faces.scalar_type() == torch::kInt32, "cloth_faces must be int32");
    TORCH_CHECK(pairs.scalar_type() == torch::kInt32, "pairs must be int32");

    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(cloth_pos.device());
    auto dmin_v = torch::full({num_cloth_verts}, r_init, opts);
    auto dmin_t = torch::full({num_cloth_faces}, r_init, opts);

    int M = static_cast<int>(pairs.size(0));
    if (M == 0) return std::make_tuple(dmin_v, dmin_t);

    int block = 128;
    int grid = (M + block - 1) / block;
    k_pt_dmin_self<<<grid, block>>>(
        M,
        cloth_pos.data_ptr<Scalar>(),
        cloth_faces.data_ptr<int>(),
        pairs.data_ptr<int>(),
        dmin_v.data_ptr<float>(),
        dmin_t.data_ptr<float>());
    CHECK_KERNEL_ERROR();
    return std::make_tuple(dmin_v, dmin_t);
}

torch::Tensor compute_ee_dmin_self(
    torch::Tensor cloth_pos,
    torch::Tensor cloth_edges,
    torch::Tensor pairs,
    int num_cloth_edges,
    float r_init)
{
    TORCH_CHECK(cloth_pos.is_cuda() && cloth_edges.is_cuda() && pairs.is_cuda(),
                "all tensors must be CUDA");
    TORCH_CHECK(cloth_pos.scalar_type() == torch::kFloat32, "cloth_pos must be float32");
    TORCH_CHECK(cloth_edges.scalar_type() == torch::kInt32, "cloth_edges must be int32");
    TORCH_CHECK(pairs.scalar_type() == torch::kInt32, "pairs must be int32");

    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(cloth_pos.device());
    auto dmin_e = torch::full({num_cloth_edges}, r_init, opts);

    int M = static_cast<int>(pairs.size(0));
    if (M == 0) return dmin_e;

    int block = 128;
    int grid = (M + block - 1) / block;
    k_ee_dmin_self<<<grid, block>>>(
        M,
        cloth_pos.data_ptr<Scalar>(),
        cloth_edges.data_ptr<int>(),
        pairs.data_ptr<int>(),
        dmin_e.data_ptr<float>());
    CHECK_KERNEL_ERROR();
    return dmin_e;
}

}  // namespace cuda_sim
