#include <torch/extension.h>
#include "cuda_common.cuh"
#include "distance.cuh"

namespace cuda_sim {

namespace {

// IPC barrier energy: B(d^2) = -kappa * (d^2 - d_hat^2)^2 * log(d^2 / d_hat^2)
// for d^2 < d_hat^2; 0 otherwise.
//
// Returns dB/d(d^2). For d^2 < d_hat^2 this is negative, so the force
//   F_v = -dB/dx_v = -B'(d^2) * grad_x(d^2)
// pushes the vertex along +grad(d^2), i.e. away from the closest triangle point.
__device__ __forceinline__ float ipc_barrier_grad(float d2, float d_hat2, float kappa) {
    if (d2 >= d_hat2) return 0.0f;
    const float eps = 1e-12f;
    float d2_safe = fmaxf(d2, eps);
    float u = d2 - d_hat2;                    // negative
    float v = logf(d2_safe / d_hat2);         // negative
    return -kappa * (2.0f * u * v + (u * u) / d2_safe);
}

__device__ __forceinline__ void atomicAddFloat3(float* base, float fx, float fy, float fz) {
    atomicAdd(base + 0, fx);
    atomicAdd(base + 1, fy);
    atomicAdd(base + 2, fz);
}

__global__ void k_ComputeIPCForce(
    int num_pairs,
    const int* __restrict__ pairs,           // [M, 2] (vertex_id, face_id)
    const Scalar* __restrict__ garment_pos,  // [N, 3]
    const Scalar* __restrict__ collider_pos, // [V_col, 3]
    const int* __restrict__ collider_faces,  // [F_col, 3]
    float kappa,
    float d_hat,
    Scalar* __restrict__ out_force)          // [N, 3]
{
    int pid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pid >= num_pairs) return;

    int vid = pairs[pid * 2 + 0];
    int fid = pairs[pid * 2 + 1];

    int i0 = collider_faces[fid * 3 + 0];
    int i1 = collider_faces[fid * 3 + 1];
    int i2 = collider_faces[fid * 3 + 2];

    Vec3 p (garment_pos + vid * 3);
    Vec3 t0(collider_pos + i0 * 3);
    Vec3 t1(collider_pos + i1 * 3);
    Vec3 t2(collider_pos + i2 * 3);

    PointTriangleDistanceType dtype = point_triangle_distance_type(p, t0, t1, t2);

    Scalar d2 = point_triangle_distance(p, t0, t1, t2, dtype);
    float d_hat2 = d_hat * d_hat;
    if (d2 >= d_hat2) return;

    float bgrad = ipc_barrier_grad((float)d2, d_hat2, kappa);
    if (bgrad == 0.0f) return;

    Scalar grad12[12] = {0};
    point_triangle_distance_gradient(p, t0, t1, t2, dtype, grad12);

    // Garment vertex is index 0 in the local 4-vertex stencil.
    // Force_v = -B'(d2) * grad_d2_w_r_t_p   (3 leading entries of grad12).
    float fx = -bgrad * (float)grad12[0];
    float fy = -bgrad * (float)grad12[1];
    float fz = -bgrad * (float)grad12[2];

    atomicAddFloat3(out_force + vid * 3, fx, fy, fz);
}

// Self-collision PT force: pairs are (cloth_vertex, cloth_face). Both sides of
// the stencil are on the cloth, so we scatter all 12 gradient slots (Newton's 3rd).
// Adjacency exclusion (vertex ∈ face) must be applied by the caller.
__global__ void k_ComputeSelfPTForce(
    int num_pairs,
    const int* __restrict__ pairs,           // [M, 2] (vertex_id, face_id)
    const Scalar* __restrict__ cloth_pos,    // [N, 3]
    const int* __restrict__ cloth_faces,     // [F, 3]
    float kappa,
    float d_hat,
    Scalar* __restrict__ out_force)          // [N, 3]
{
    int pid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pid >= num_pairs) return;

    int vid = pairs[pid * 2 + 0];
    int fid = pairs[pid * 2 + 1];

    int i0 = cloth_faces[fid * 3 + 0];
    int i1 = cloth_faces[fid * 3 + 1];
    int i2 = cloth_faces[fid * 3 + 2];

    Vec3 p (cloth_pos + vid * 3);
    Vec3 t0(cloth_pos + i0 * 3);
    Vec3 t1(cloth_pos + i1 * 3);
    Vec3 t2(cloth_pos + i2 * 3);

    PointTriangleDistanceType dtype = point_triangle_distance_type(p, t0, t1, t2);
    Scalar d2 = point_triangle_distance(p, t0, t1, t2, dtype);
    float d_hat2 = d_hat * d_hat;
    if (d2 >= d_hat2) return;

    float bgrad = ipc_barrier_grad((float)d2, d_hat2, kappa);
    if (bgrad == 0.0f) return;

    Scalar grad12[12] = {0};
    point_triangle_distance_gradient(p, t0, t1, t2, dtype, grad12);

    // F = -B'(d²) · grad d², scattered to all 4 stencil endpoints.
    atomicAddFloat3(out_force + vid * 3, -bgrad*(float)grad12[0],  -bgrad*(float)grad12[1],  -bgrad*(float)grad12[2]);
    atomicAddFloat3(out_force + i0  * 3, -bgrad*(float)grad12[3],  -bgrad*(float)grad12[4],  -bgrad*(float)grad12[5]);
    atomicAddFloat3(out_force + i1  * 3, -bgrad*(float)grad12[6],  -bgrad*(float)grad12[7],  -bgrad*(float)grad12[8]);
    atomicAddFloat3(out_force + i2  * 3, -bgrad*(float)grad12[9],  -bgrad*(float)grad12[10], -bgrad*(float)grad12[11]);
}

// Self-collision EE force: pairs are (edge_a, edge_b) on the same cloth. All 4
// endpoints receive force. Adjacency (any common vertex) and duplicate-pair
// dedup (a < b) must be applied by the caller.
__global__ void k_ComputeSelfEEForce(
    int num_pairs,
    const int* __restrict__ pairs,           // [M, 2] (edge_a, edge_b)
    const Scalar* __restrict__ cloth_pos,
    const int* __restrict__ cloth_edges,     // [E, 2]
    float kappa,
    float d_hat,
    Scalar* __restrict__ out_force)
{
    int pid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pid >= num_pairs) return;

    int ea = pairs[pid * 2 + 0];
    int eb = pairs[pid * 2 + 1];

    int ia = cloth_edges[ea * 2 + 0];
    int ib = cloth_edges[ea * 2 + 1];
    int ja = cloth_edges[eb * 2 + 0];
    int jb = cloth_edges[eb * 2 + 1];

    Vec3 ea0(cloth_pos + ia * 3);
    Vec3 ea1(cloth_pos + ib * 3);
    Vec3 eb0(cloth_pos + ja * 3);
    Vec3 eb1(cloth_pos + jb * 3);

    EdgeEdgeDistanceType dtype = edge_edge_distance_type(ea0, ea1, eb0, eb1);
    Scalar d2 = edge_edge_distance(ea0, ea1, eb0, eb1, dtype);
    float d_hat2 = d_hat * d_hat;
    if (d2 >= d_hat2) return;

    float bgrad = ipc_barrier_grad((float)d2, d_hat2, kappa);
    if (bgrad == 0.0f) return;

    Scalar grad12[12] = {0};
    edge_edge_distance_gradient(ea0, ea1, eb0, eb1, dtype, grad12);

    atomicAddFloat3(out_force + ia * 3, -bgrad*(float)grad12[0],  -bgrad*(float)grad12[1],  -bgrad*(float)grad12[2]);
    atomicAddFloat3(out_force + ib * 3, -bgrad*(float)grad12[3],  -bgrad*(float)grad12[4],  -bgrad*(float)grad12[5]);
    atomicAddFloat3(out_force + ja * 3, -bgrad*(float)grad12[6],  -bgrad*(float)grad12[7],  -bgrad*(float)grad12[8]);
    atomicAddFloat3(out_force + jb * 3, -bgrad*(float)grad12[9],  -bgrad*(float)grad12[10], -bgrad*(float)grad12[11]);
}

// Edge-edge IPC force. Stencil order is (ea0, ea1, eb0, eb1) where the EA edge
// is on the *garment* side; only ea0 and ea1 (slots 0, 1 of the 12-element gradient)
// receive force. eb-slots are dropped because the collider is treated as kinematic.
__global__ void k_ComputeIPCEEForce(
    int num_pairs,
    const int* __restrict__ pairs,                  // [M, 2] (g_edge_id, c_edge_id)
    const Scalar* __restrict__ garment_pos,         // [N_g, 3]
    const int* __restrict__ garment_edges,          // [E_g, 2] indices into garment_pos
    const Scalar* __restrict__ collider_pos,        // [V_c, 3]
    const int* __restrict__ collider_edges,         // [E_c, 2] indices into collider_pos
    float kappa,
    float d_hat,
    Scalar* __restrict__ out_force)                 // [N_g, 3]
{
    int pid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pid >= num_pairs) return;

    int ge = pairs[pid * 2 + 0];
    int ce = pairs[pid * 2 + 1];

    int ia = garment_edges[ge * 2 + 0];
    int ib = garment_edges[ge * 2 + 1];
    int ja = collider_edges[ce * 2 + 0];
    int jb = collider_edges[ce * 2 + 1];

    Vec3 ea0(garment_pos  + ia * 3);
    Vec3 ea1(garment_pos  + ib * 3);
    Vec3 eb0(collider_pos + ja * 3);
    Vec3 eb1(collider_pos + jb * 3);

    EdgeEdgeDistanceType dtype = edge_edge_distance_type(ea0, ea1, eb0, eb1);
    Scalar d2 = edge_edge_distance(ea0, ea1, eb0, eb1, dtype);
    float d_hat2 = d_hat * d_hat;
    if (d2 >= d_hat2) return;

    float bgrad = ipc_barrier_grad((float)d2, d_hat2, kappa);
    if (bgrad == 0.0f) return;

    Scalar grad12[12] = {0};
    edge_edge_distance_gradient(ea0, ea1, eb0, eb1, dtype, grad12);

    // Garment edge endpoints are stencil slots 0 (ea0) and 1 (ea1).
    float fx0 = -bgrad * (float)grad12[0];
    float fy0 = -bgrad * (float)grad12[1];
    float fz0 = -bgrad * (float)grad12[2];
    float fx1 = -bgrad * (float)grad12[3];
    float fy1 = -bgrad * (float)grad12[4];
    float fz1 = -bgrad * (float)grad12[5];

    atomicAddFloat3(out_force + ia * 3, fx0, fy0, fz0);
    atomicAddFloat3(out_force + ib * 3, fx1, fy1, fz1);
}

}  // anonymous namespace

torch::Tensor compute_ipc_force(
    torch::Tensor garment_pos,
    torch::Tensor collider_pos,
    torch::Tensor collider_faces,
    torch::Tensor pairs,
    float kappa,
    float d_hat)
{
    TORCH_CHECK(garment_pos.is_cuda() && collider_pos.is_cuda() &&
                collider_faces.is_cuda() && pairs.is_cuda(),
                "all tensors must be CUDA");
    TORCH_CHECK(garment_pos.scalar_type() == torch::kFloat32, "garment_pos must be float32");
    TORCH_CHECK(collider_pos.scalar_type() == torch::kFloat32, "collider_pos must be float32");
    TORCH_CHECK(collider_faces.scalar_type() == torch::kInt32, "collider_faces must be int32");
    TORCH_CHECK(pairs.scalar_type() == torch::kInt32, "pairs must be int32");
    TORCH_CHECK(garment_pos.is_contiguous() && collider_pos.is_contiguous() &&
                collider_faces.is_contiguous() && pairs.is_contiguous(),
                "all tensors must be contiguous");
    TORCH_CHECK(garment_pos.dim() == 2 && garment_pos.size(1) == 3, "garment_pos: [N, 3]");
    TORCH_CHECK(collider_pos.dim() == 2 && collider_pos.size(1) == 3, "collider_pos: [V_col, 3]");
    TORCH_CHECK(collider_faces.dim() == 2 && collider_faces.size(1) == 3, "collider_faces: [F_col, 3]");
    TORCH_CHECK(pairs.dim() == 2 && pairs.size(1) == 2, "pairs: [M, 2]");
    TORCH_CHECK(kappa >= 0.0f && d_hat > 0.0f, "kappa>=0 and d_hat>0");

    int N = static_cast<int>(garment_pos.size(0));
    int M = static_cast<int>(pairs.size(0));

    auto force = torch::zeros_like(garment_pos);

    if (M == 0) return force;

    int block = 128;
    int grid = (M + block - 1) / block;
    k_ComputeIPCForce<<<grid, block>>>(
        M,
        pairs.data_ptr<int>(),
        garment_pos.data_ptr<Scalar>(),
        collider_pos.data_ptr<Scalar>(),
        collider_faces.data_ptr<int>(),
        kappa,
        d_hat,
        force.data_ptr<Scalar>());
    CHECK_KERNEL_ERROR();
    return force;
}

torch::Tensor compute_ipc_pt_force_self(
    torch::Tensor cloth_pos,
    torch::Tensor cloth_faces,
    torch::Tensor pairs,
    float kappa,
    float d_hat)
{
    TORCH_CHECK(cloth_pos.is_cuda() && cloth_faces.is_cuda() && pairs.is_cuda(),
                "all tensors must be CUDA");
    TORCH_CHECK(cloth_pos.scalar_type() == torch::kFloat32, "cloth_pos must be float32");
    TORCH_CHECK(cloth_faces.scalar_type() == torch::kInt32, "cloth_faces must be int32");
    TORCH_CHECK(pairs.scalar_type() == torch::kInt32, "pairs must be int32");
    TORCH_CHECK(cloth_pos.is_contiguous() && cloth_faces.is_contiguous() && pairs.is_contiguous(),
                "all tensors must be contiguous");
    TORCH_CHECK(cloth_pos.dim() == 2 && cloth_pos.size(1) == 3, "cloth_pos: [N, 3]");
    TORCH_CHECK(cloth_faces.dim() == 2 && cloth_faces.size(1) == 3, "cloth_faces: [F, 3]");
    TORCH_CHECK(pairs.dim() == 2 && pairs.size(1) == 2, "pairs: [M, 2]");
    TORCH_CHECK(kappa >= 0.0f && d_hat > 0.0f, "kappa>=0 and d_hat>0");

    int M = static_cast<int>(pairs.size(0));
    auto force = torch::zeros_like(cloth_pos);
    if (M == 0) return force;

    int block = 128;
    int grid = (M + block - 1) / block;
    k_ComputeSelfPTForce<<<grid, block>>>(
        M,
        pairs.data_ptr<int>(),
        cloth_pos.data_ptr<Scalar>(),
        cloth_faces.data_ptr<int>(),
        kappa,
        d_hat,
        force.data_ptr<Scalar>());
    CHECK_KERNEL_ERROR();
    return force;
}

torch::Tensor compute_ipc_ee_force_self(
    torch::Tensor cloth_pos,
    torch::Tensor cloth_edges,
    torch::Tensor pairs,
    float kappa,
    float d_hat)
{
    TORCH_CHECK(cloth_pos.is_cuda() && cloth_edges.is_cuda() && pairs.is_cuda(),
                "all tensors must be CUDA");
    TORCH_CHECK(cloth_pos.scalar_type() == torch::kFloat32, "cloth_pos must be float32");
    TORCH_CHECK(cloth_edges.scalar_type() == torch::kInt32, "cloth_edges must be int32");
    TORCH_CHECK(pairs.scalar_type() == torch::kInt32, "pairs must be int32");
    TORCH_CHECK(cloth_pos.is_contiguous() && cloth_edges.is_contiguous() && pairs.is_contiguous(),
                "all tensors must be contiguous");
    TORCH_CHECK(cloth_edges.dim() == 2 && cloth_edges.size(1) == 2, "cloth_edges: [E, 2]");
    TORCH_CHECK(pairs.dim() == 2 && pairs.size(1) == 2, "pairs: [M, 2]");
    TORCH_CHECK(kappa >= 0.0f && d_hat > 0.0f, "kappa>=0 and d_hat>0");

    int M = static_cast<int>(pairs.size(0));
    auto force = torch::zeros_like(cloth_pos);
    if (M == 0) return force;

    int block = 128;
    int grid = (M + block - 1) / block;
    k_ComputeSelfEEForce<<<grid, block>>>(
        M,
        pairs.data_ptr<int>(),
        cloth_pos.data_ptr<Scalar>(),
        cloth_edges.data_ptr<int>(),
        kappa,
        d_hat,
        force.data_ptr<Scalar>());
    CHECK_KERNEL_ERROR();
    return force;
}

torch::Tensor compute_ipc_ee_force(
    torch::Tensor garment_pos,
    torch::Tensor garment_edges,
    torch::Tensor collider_pos,
    torch::Tensor collider_edges,
    torch::Tensor pairs,
    float kappa,
    float d_hat)
{
    TORCH_CHECK(garment_pos.is_cuda() && garment_edges.is_cuda() &&
                collider_pos.is_cuda() && collider_edges.is_cuda() && pairs.is_cuda(),
                "all tensors must be CUDA");
    TORCH_CHECK(garment_pos.scalar_type() == torch::kFloat32, "garment_pos must be float32");
    TORCH_CHECK(collider_pos.scalar_type() == torch::kFloat32, "collider_pos must be float32");
    TORCH_CHECK(garment_edges.scalar_type() == torch::kInt32, "garment_edges must be int32");
    TORCH_CHECK(collider_edges.scalar_type() == torch::kInt32, "collider_edges must be int32");
    TORCH_CHECK(pairs.scalar_type() == torch::kInt32, "pairs must be int32");
    TORCH_CHECK(garment_pos.is_contiguous() && garment_edges.is_contiguous() &&
                collider_pos.is_contiguous() && collider_edges.is_contiguous() &&
                pairs.is_contiguous(), "all tensors must be contiguous");
    TORCH_CHECK(garment_edges.dim() == 2 && garment_edges.size(1) == 2, "garment_edges: [E_g, 2]");
    TORCH_CHECK(collider_edges.dim() == 2 && collider_edges.size(1) == 2, "collider_edges: [E_c, 2]");
    TORCH_CHECK(pairs.dim() == 2 && pairs.size(1) == 2, "pairs: [M, 2]");
    TORCH_CHECK(kappa >= 0.0f && d_hat > 0.0f, "kappa>=0 and d_hat>0");

    int M = static_cast<int>(pairs.size(0));
    auto force = torch::zeros_like(garment_pos);
    if (M == 0) return force;

    int block = 128;
    int grid = (M + block - 1) / block;
    k_ComputeIPCEEForce<<<grid, block>>>(
        M,
        pairs.data_ptr<int>(),
        garment_pos.data_ptr<Scalar>(),
        garment_edges.data_ptr<int>(),
        collider_pos.data_ptr<Scalar>(),
        collider_edges.data_ptr<int>(),
        kappa,
        d_hat,
        force.data_ptr<Scalar>());
    CHECK_KERNEL_ERROR();
    return force;
}

}  // namespace cuda_sim
