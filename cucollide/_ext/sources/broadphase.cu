#include <torch/extension.h>
#include "bvh.cuh"

namespace cuda_sim {

namespace {

constexpr int MAX_TRAVERSAL_STACK = 64;

__global__ void k_QueryCandidatePairs(
    int num_query,
    const Scalar* __restrict__ query_pos,         // [N, 3]
    const BVHNode64* __restrict__ nodes,
    const uint32_t* __restrict__ sorted_objIDs,
    int num_faces,
    float radius,
    int* __restrict__ out_pairs,                  // [max_pairs * 2]
    int* __restrict__ out_count,                  // scalar atomic
    int max_pairs)
{
    int qid = blockIdx.x * blockDim.x + threadIdx.x;
    if (qid >= num_query) return;

    float vx = query_pos[qid * 3 + 0];
    float vy = query_pos[qid * 3 + 1];
    float vz = query_pos[qid * 3 + 2];

    uint32_t stack[MAX_TRAVERSAL_STACK];
    int top = 0;
    stack[top++] = 0u;  // root

    while (top > 0) {
        uint32_t node_id = stack[--top];
        const BVHNode64 node = nodes[node_id];

        #pragma unroll
        for (int side = 0; side < 2; ++side) {
            uint32_t child_idx = (side == 0) ? node.leftIdx : node.rightIdx;
            const AABBf& child_aabb = node.bounds[side];

            bool overlap = (vx >= child_aabb.min_x - radius) && (vx <= child_aabb.max_x + radius)
                        && (vy >= child_aabb.min_y - radius) && (vy <= child_aabb.max_y + radius)
                        && (vz >= child_aabb.min_z - radius) && (vz <= child_aabb.max_z + radius);
            if (!overlap) continue;

            bool is_leaf = (child_idx & 0x80000000u) != 0;
            uint32_t actual_idx = child_idx & 0x7FFFFFFFu;

            if (is_leaf) {
                uint32_t face_id = sorted_objIDs[actual_idx];
                int slot = atomicAdd(out_count, 1);
                // slot >= 0 guards against the signed counter wrapping past
                // INT_MAX (reachable with a mis-scaled radius that overlaps
                // everything): a negative wrapped slot would otherwise pass the
                // < max_pairs test and write out of bounds.
                if (slot >= 0 && slot < max_pairs) {
                    out_pairs[slot * 2 + 0] = qid;
                    out_pairs[slot * 2 + 1] = (int)face_id;
                }
                // overflow case: slot >= max_pairs, kernel still increments out_count
                // so caller can detect overflow on host side.
            } else {
                if (top < MAX_TRAVERSAL_STACK) {
                    stack[top++] = actual_idx;
                }
                // else: silent stack overflow — extremely unbalanced tree
            }
        }
    }
}

__global__ void k_QueryEdgeEdgePairs(
    int num_query_edges,
    const Scalar* __restrict__ query_edge_pos,    // [N, 2, 3] = (a, b)
    const BVHNode64* __restrict__ nodes,
    const uint32_t* __restrict__ sorted_objIDs,
    int num_mesh_edges,
    float radius,
    int* __restrict__ out_pairs,                  // [max_pairs * 2]
    int* __restrict__ out_count,
    int max_pairs)
{
    int qid = blockIdx.x * blockDim.x + threadIdx.x;
    if (qid >= num_query_edges) return;

    // Edge AABB from its 2 endpoints.
    const Scalar* base = query_edge_pos + qid * 6;
    float ax = base[0], ay = base[1], az = base[2];
    float bx = base[3], by = base[4], bz = base[5];
    float qmin_x = fminf(ax, bx), qmax_x = fmaxf(ax, bx);
    float qmin_y = fminf(ay, by), qmax_y = fmaxf(ay, by);
    float qmin_z = fminf(az, bz), qmax_z = fmaxf(az, bz);

    uint32_t stack[MAX_TRAVERSAL_STACK];
    int top = 0;
    stack[top++] = 0u;

    while (top > 0) {
        uint32_t node_id = stack[--top];
        const BVHNode64 node = nodes[node_id];

        #pragma unroll
        for (int side = 0; side < 2; ++side) {
            uint32_t child_idx = (side == 0) ? node.leftIdx : node.rightIdx;
            const AABBf& cb = node.bounds[side];

            // AABB-vs-AABB overlap with ``radius`` margin on the child side.
            bool no_overlap = (qmax_x < cb.min_x - radius) || (qmin_x > cb.max_x + radius)
                           || (qmax_y < cb.min_y - radius) || (qmin_y > cb.max_y + radius)
                           || (qmax_z < cb.min_z - radius) || (qmin_z > cb.max_z + radius);
            if (no_overlap) continue;

            bool is_leaf = (child_idx & 0x80000000u) != 0;
            uint32_t actual_idx = child_idx & 0x7FFFFFFFu;

            if (is_leaf) {
                uint32_t edge_id = sorted_objIDs[actual_idx];
                int slot = atomicAdd(out_count, 1);
                // slot >= 0 guards against the signed counter wrapping past
                // INT_MAX (reachable with a mis-scaled radius that overlaps
                // everything): a negative wrapped slot would otherwise pass the
                // < max_pairs test and write out of bounds.
                if (slot >= 0 && slot < max_pairs) {
                    out_pairs[slot * 2 + 0] = qid;
                    out_pairs[slot * 2 + 1] = (int)edge_id;
                }
            } else if (top < MAX_TRAVERSAL_STACK) {
                stack[top++] = actual_idx;
            }
        }
    }
}

}  // anonymous namespace

torch::Tensor query_candidate_pairs(
    const BVH& bvh,
    torch::Tensor query_pos,
    float radius,
    int max_pairs)
{
    TORCH_CHECK(query_pos.is_cuda(), "query_pos must be CUDA");
    TORCH_CHECK(query_pos.scalar_type() == torch::kFloat32, "query_pos must be float32");
    TORCH_CHECK(query_pos.is_contiguous(), "query_pos must be contiguous");
    TORCH_CHECK(query_pos.dim() == 2 && query_pos.size(1) == 3, "query_pos must be [N, 3]");
    TORCH_CHECK(radius >= 0.0f, "radius must be >= 0");
    TORCH_CHECK(max_pairs > 0, "max_pairs must be > 0");

    int N = static_cast<int>(query_pos.size(0));
    int num_faces = bvh.getNumFaces();

    auto i32_opts = torch::TensorOptions().dtype(torch::kInt32).device(query_pos.device());
    auto pairs = torch::empty({max_pairs, 2}, i32_opts);
    auto count = torch::zeros({1}, i32_opts);

    if (N == 0 || num_faces < 2) {
        // Empty query or BVH has no internal nodes (single or zero face).
        // For num_faces == 1 we could still test a single AABB but punt for now.
        return pairs.narrow(0, 0, 0);
    }

    int block = 128;
    int grid = (N + block - 1) / block;
    k_QueryCandidatePairs<<<grid, block>>>(
        N,
        query_pos.data_ptr<Scalar>(),
        bvh.getNodes(),
        bvh.getObjIDs(),
        num_faces,
        radius,
        pairs.data_ptr<int>(),
        count.data_ptr<int>(),
        max_pairs);
    CHECK_KERNEL_ERROR();

    int host_count = 0;
    CUDA_CHECK(cudaMemcpy(&host_count, count.data_ptr<int>(), sizeof(int), cudaMemcpyDeviceToHost));

    TORCH_CHECK(host_count >= 0 && host_count <= max_pairs,
                "Candidate pair buffer overflow: produced ", host_count,
                " pairs, max_pairs=", max_pairs, ". Increase max_pairs "
                "(a negative count means the pair counter overflowed INT_MAX; "
                "check that radius is in the mesh's world units).");

    return pairs.narrow(0, 0, host_count);
}

torch::Tensor query_edge_edge_pairs(
    const BVH& bvh,
    torch::Tensor query_edge_pos,          // [N, 2, 3]
    float radius,
    int max_pairs)
{
    TORCH_CHECK(query_edge_pos.is_cuda(), "query_edge_pos must be CUDA");
    TORCH_CHECK(query_edge_pos.scalar_type() == torch::kFloat32, "query_edge_pos must be float32");
    TORCH_CHECK(query_edge_pos.is_contiguous(), "query_edge_pos must be contiguous");
    TORCH_CHECK(query_edge_pos.dim() == 3 && query_edge_pos.size(1) == 2 && query_edge_pos.size(2) == 3,
                "query_edge_pos must be [N, 2, 3]");
    TORCH_CHECK(radius >= 0.0f, "radius must be >= 0");
    TORCH_CHECK(max_pairs > 0, "max_pairs must be > 0");

    int N = static_cast<int>(query_edge_pos.size(0));
    int num_mesh_edges = bvh.getNumFaces();  // BVH primitive count = mesh edges

    auto i32_opts = torch::TensorOptions().dtype(torch::kInt32).device(query_edge_pos.device());
    auto pairs = torch::empty({max_pairs, 2}, i32_opts);
    auto count = torch::zeros({1}, i32_opts);

    if (N == 0 || num_mesh_edges < 2) {
        return pairs.narrow(0, 0, 0);
    }

    int block = 128;
    int grid = (N + block - 1) / block;
    k_QueryEdgeEdgePairs<<<grid, block>>>(
        N,
        query_edge_pos.data_ptr<Scalar>(),
        bvh.getNodes(),
        bvh.getObjIDs(),
        num_mesh_edges,
        radius,
        pairs.data_ptr<int>(),
        count.data_ptr<int>(),
        max_pairs);
    CHECK_KERNEL_ERROR();

    int host_count = 0;
    CUDA_CHECK(cudaMemcpy(&host_count, count.data_ptr<int>(), sizeof(int), cudaMemcpyDeviceToHost));

    TORCH_CHECK(host_count >= 0 && host_count <= max_pairs,
                "Edge-edge candidate pair buffer overflow: produced ", host_count,
                " pairs, max_pairs=", max_pairs, ".");

    return pairs.narrow(0, 0, host_count);
}

}  // namespace cuda_sim
