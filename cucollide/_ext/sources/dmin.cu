// Per-primitive minimum-distance queries (narrow phase).
//
// Inputs are candidate pairs from broadphase (point-triangle or edge-edge).
// Each pair contributes its exact PT/EE squared distance, taken as a min via
// atomicMin into per-query-primitive scalar buffers. Outputs are *unsigned
// distances* (sqrt of d²), capped at the search radius passed at allocation
// time; a primitive that received no candidate pair keeps its initial value
// (= search radius, sentinel).
//
// Kernels:
//   k_pt_dmin:           per-pair PT distance; atomicMin into dmin_v[query_v]
//   k_ee_dmin:           per-pair EE distance; atomicMin into dmin_eg[query_e]
//   k_pt_dmin_face_side: per-pair PT distance from mesh vertices to a query
//                        face; atomicMin into dmin_t[query_f]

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
    const Scalar* __restrict__ query_pos,      // [N_q, 3]
    const Scalar* __restrict__ mesh_pos,       // [V_m, 3]
    const int* __restrict__ mesh_faces,        // [F_m, 3]
    const int* __restrict__ pairs,             // [M, 2] (query_v, mesh_f)
    float* __restrict__ dmin_v)                // [N_q] query-side per-vertex min
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_pairs) return;

    int v = pairs[idx * 2 + 0];
    int f = pairs[idx * 2 + 1];

    Vec3 p(&query_pos[v * 3]);
    int t0 = mesh_faces[f * 3 + 0];
    int t1 = mesh_faces[f * 3 + 1];
    int t2 = mesh_faces[f * 3 + 2];
    Vec3 a(&mesh_pos[t0 * 3]);
    Vec3 b(&mesh_pos[t1 * 3]);
    Vec3 c(&mesh_pos[t2 * 3]);

    PointTriangleDistanceType dtype = point_triangle_distance_type(p, a, b, c);
    Scalar d2 = point_triangle_distance(p, a, b, c, dtype);
    if (!((float)d2 >= 0.0f)) return;  // skip NaN: fmaxf(NaN,0)=0 would win atomicMin
    float d = sqrtf(fmaxf((float)d2, 0.0f));

    atomicMinFloat(&dmin_v[v], d);
}

__global__ void k_ee_dmin(
    int num_pairs,
    const Scalar* __restrict__ query_pos,      // [N_q, 3]
    const int* __restrict__ query_edges,       // [E_q, 2]
    const Scalar* __restrict__ mesh_pos,       // [V_m, 3]
    const int* __restrict__ mesh_edges,        // [E_m, 2]
    const int* __restrict__ pairs,             // [M, 2] (q_edge, m_edge)
    float* __restrict__ dmin_eg)               // [E_q] query-side per-edge min
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_pairs) return;

    int eg = pairs[idx * 2 + 0];
    int ec = pairs[idx * 2 + 1];

    int a0 = query_edges[eg * 2 + 0];
    int a1 = query_edges[eg * 2 + 1];
    int b0 = mesh_edges[ec * 2 + 0];
    int b1 = mesh_edges[ec * 2 + 1];

    Vec3 ea0(&query_pos[a0 * 3]);
    Vec3 ea1(&query_pos[a1 * 3]);
    Vec3 eb0(&mesh_pos[b0 * 3]);
    Vec3 eb1(&mesh_pos[b1 * 3]);

    EdgeEdgeDistanceType dtype = edge_edge_distance_type(ea0, ea1, eb0, eb1);
    Scalar d2 = edge_edge_distance(ea0, ea1, eb0, eb1, dtype);
    if (!((float)d2 >= 0.0f)) return;  // skip NaN: fmaxf(NaN,0)=0 would win atomicMin
    float d = sqrtf(fmaxf((float)d2, 0.0f));

    atomicMinFloat(&dmin_eg[eg], d);
}

// Face-side PT dmin: pairs come from querying MESH vertices against a query-mesh
// face BVH. Each pair (mesh_v, query_f) updates dmin_t[query_f] only. This
// complements the standard PT pass (query vertices vs mesh faces): together they
// catch a face sliding over a sharp vertex on either side.
__global__ void k_pt_dmin_face_side(
    int num_pairs,
    const Scalar* __restrict__ mesh_pos,       // [V_m, 3] — query points
    const Scalar* __restrict__ query_pos,      // [N_q, 3] — face vert positions
    const int* __restrict__ query_faces,       // [F_q, 3]
    const int* __restrict__ pairs,             // [M, 2] (mesh_v, query_f)
    float* __restrict__ dmin_t)                // [F_q]
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_pairs) return;

    int q = pairs[idx * 2 + 0];   // mesh vertex
    int f = pairs[idx * 2 + 1];   // query face

    Vec3 p(&mesh_pos[q * 3]);
    int t0 = query_faces[f * 3 + 0];
    int t1 = query_faces[f * 3 + 1];
    int t2 = query_faces[f * 3 + 2];
    Vec3 a(&query_pos[t0 * 3]);
    Vec3 b(&query_pos[t1 * 3]);
    Vec3 c(&query_pos[t2 * 3]);

    PointTriangleDistanceType dtype = point_triangle_distance_type(p, a, b, c);
    Scalar d2 = point_triangle_distance(p, a, b, c, dtype);
    if (!((float)d2 >= 0.0f)) return;  // skip NaN: fmaxf(NaN,0)=0 would win atomicMin
    float d = sqrtf(fmaxf((float)d2, 0.0f));

    atomicMinFloat(&dmin_t[f], d);
}

}  // anonymous namespace

// ───────────────────────── Public C++ entries ─────────────────────────

torch::Tensor compute_pt_dmin(
    torch::Tensor query_pos,
    torch::Tensor mesh_pos,
    torch::Tensor mesh_faces,
    torch::Tensor pairs,
    int num_query_verts,
    float r_init)
{
    TORCH_CHECK(query_pos.is_cuda() && mesh_pos.is_cuda() && mesh_faces.is_cuda()
                && pairs.is_cuda(),
                "all tensors must be CUDA");
    TORCH_CHECK(query_pos.scalar_type() == torch::kFloat32, "query_pos must be float32");
    TORCH_CHECK(mesh_pos.scalar_type() == torch::kFloat32, "mesh_pos must be float32");
    TORCH_CHECK(mesh_faces.scalar_type() == torch::kInt32, "mesh_faces must be int32");
    TORCH_CHECK(pairs.scalar_type() == torch::kInt32, "pairs must be int32");
    TORCH_CHECK(num_query_verts > 0, "num_query_verts must be > 0");
    TORCH_CHECK(query_pos.is_contiguous() && mesh_pos.is_contiguous()
                && mesh_faces.is_contiguous() && pairs.is_contiguous(),
                "all tensors must be contiguous");
    TORCH_CHECK(pairs.dim() == 2 && pairs.size(1) == 2, "pairs must be [M, 2]");

    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(query_pos.device());
    auto dmin_v = torch::full({num_query_verts}, r_init, opts);

    int M = static_cast<int>(pairs.size(0));
    if (M == 0) return dmin_v;

    int block = 128;
    int grid = (M + block - 1) / block;
    k_pt_dmin<<<grid, block>>>(
        M,
        query_pos.data_ptr<Scalar>(),
        mesh_pos.data_ptr<Scalar>(),
        mesh_faces.data_ptr<int>(),
        pairs.data_ptr<int>(),
        dmin_v.data_ptr<float>());
    CHECK_KERNEL_ERROR();
    return dmin_v;
}

torch::Tensor compute_ee_dmin(
    torch::Tensor query_pos,
    torch::Tensor query_edges,
    torch::Tensor mesh_pos,
    torch::Tensor mesh_edges,
    torch::Tensor pairs,
    int num_query_edges,
    float r_init)
{
    TORCH_CHECK(query_pos.is_cuda() && query_edges.is_cuda()
                && mesh_pos.is_cuda() && mesh_edges.is_cuda()
                && pairs.is_cuda(),
                "all tensors must be CUDA");
    TORCH_CHECK(query_pos.scalar_type() == torch::kFloat32, "query_pos must be float32");
    TORCH_CHECK(query_edges.scalar_type() == torch::kInt32, "query_edges must be int32");
    TORCH_CHECK(mesh_pos.scalar_type() == torch::kFloat32, "mesh_pos must be float32");
    TORCH_CHECK(mesh_edges.scalar_type() == torch::kInt32, "mesh_edges must be int32");
    TORCH_CHECK(pairs.scalar_type() == torch::kInt32, "pairs must be int32");
    TORCH_CHECK(num_query_edges > 0, "num_query_edges must be > 0");
    TORCH_CHECK(query_pos.is_contiguous() && query_edges.is_contiguous()
                && mesh_pos.is_contiguous() && mesh_edges.is_contiguous()
                && pairs.is_contiguous(),
                "all tensors must be contiguous");
    TORCH_CHECK(pairs.dim() == 2 && pairs.size(1) == 2, "pairs must be [M, 2]");

    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(query_pos.device());
    auto dmin_eg = torch::full({num_query_edges}, r_init, opts);

    int M = static_cast<int>(pairs.size(0));
    if (M == 0) return dmin_eg;

    int block = 128;
    int grid = (M + block - 1) / block;
    k_ee_dmin<<<grid, block>>>(
        M,
        query_pos.data_ptr<Scalar>(),
        query_edges.data_ptr<int>(),
        mesh_pos.data_ptr<Scalar>(),
        mesh_edges.data_ptr<int>(),
        pairs.data_ptr<int>(),
        dmin_eg.data_ptr<float>());
    CHECK_KERNEL_ERROR();
    return dmin_eg;
}

torch::Tensor compute_pt_dmin_face_side(
    torch::Tensor mesh_pos,
    torch::Tensor query_pos,
    torch::Tensor query_faces,
    torch::Tensor pairs,
    int num_query_faces,
    float r_init)
{
    TORCH_CHECK(mesh_pos.is_cuda() && query_pos.is_cuda()
                && query_faces.is_cuda() && pairs.is_cuda(),
                "all tensors must be CUDA");
    TORCH_CHECK(mesh_pos.scalar_type() == torch::kFloat32, "mesh_pos must be float32");
    TORCH_CHECK(query_pos.scalar_type() == torch::kFloat32, "query_pos must be float32");
    TORCH_CHECK(query_faces.scalar_type() == torch::kInt32, "query_faces must be int32");
    TORCH_CHECK(pairs.scalar_type() == torch::kInt32, "pairs must be int32");
    TORCH_CHECK(num_query_faces > 0, "num_query_faces must be > 0");
    TORCH_CHECK(mesh_pos.is_contiguous() && query_pos.is_contiguous()
                && query_faces.is_contiguous() && pairs.is_contiguous(),
                "all tensors must be contiguous");
    TORCH_CHECK(pairs.dim() == 2 && pairs.size(1) == 2, "pairs must be [M, 2]");

    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(query_pos.device());
    auto dmin_t = torch::full({num_query_faces}, r_init, opts);

    int M = static_cast<int>(pairs.size(0));
    if (M == 0) return dmin_t;

    int block = 128;
    int grid = (M + block - 1) / block;
    k_pt_dmin_face_side<<<grid, block>>>(
        M,
        mesh_pos.data_ptr<Scalar>(),
        query_pos.data_ptr<Scalar>(),
        query_faces.data_ptr<int>(),
        pairs.data_ptr<int>(),
        dmin_t.data_ptr<float>());
    CHECK_KERNEL_ERROR();
    return dmin_t;
}

}  // namespace cuda_sim
