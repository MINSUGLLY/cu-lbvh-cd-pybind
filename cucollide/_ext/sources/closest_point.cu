// Closest-face point-triangle signed distance per query point.
//
// Two-pass design:
//   Pass 1 (k_pt_closest_face): each pair (query_v, mesh_f) atomicMin's a
//     packed uint64 = (float_bits(d²) << 32) | face_id  into best_packed[v].
//     For non-negative floats, IEEE-754 bit ordering matches numerical order,
//     so atomicMin selects the pair with smallest d² (tiebreaker: lower
//     face_id). Vertices with no pair retain the sentinel ``UINT64_MAX``.
//
//   Pass 2 (k_pt_recover_sd_normal): per query vertex, unpack the winning
//     face_id, recompute the exact closest point q on that triangle, and report
//     the signed distance |p-q| (positive outside, negative inside, per the CCW
//     face normal) plus the unit outward normal toward q — accurate even when
//     the closest feature is an edge or vertex. Vertices with no winning pair
//     receive ``signed_dist = +inf`` and ``normal = (0,0,0)``.
//
// The caller gets (signed_dist, normal, face_id) and decides what to do with a
// penetrating point; a consistent CCW outward winding is required for the sign
// to be meaningful.

#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "cuda_common.cuh"
#include "distance.cuh"

namespace cuda_sim {

namespace {

// Packed uint64 ordering: float bits in high 32, face_id in low 32. atomicMin
// picks smallest float bits first, then smallest face_id. Face_id sentinel for
// "no candidate yet" is the high 32 bits of UINT64_MAX (all ones), giving
// d² = +inf which is larger than any real d².
constexpr uint64_t SENTINEL_PACK = 0xFFFFFFFFFFFFFFFFULL;

__device__ __forceinline__ uint64_t pack_dist_face(float d2, int face_id) {
    uint64_t u = (uint64_t)__float_as_uint(d2);
    return (u << 32) | (uint32_t)face_id;
}

__device__ __forceinline__ void unpack_dist_face(uint64_t p, float& d2, int& face_id) {
    d2 = __uint_as_float((uint32_t)(p >> 32));
    face_id = (int)(uint32_t)(p & 0xFFFFFFFFULL);
}

__global__ void k_pt_closest_face(
    int num_pairs,
    const Scalar* __restrict__ query_pos,
    const Scalar* __restrict__ mesh_pos,
    const int* __restrict__ mesh_faces,
    const int* __restrict__ pairs,
    unsigned long long* __restrict__ best_packed)   // [N_q] uint64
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
    // Skip NaN distances (e.g. a NaN mesh vertex): fmaxf(NaN, 0) would return 0
    // and this pair would win every atomicMin, writing NaN sd/normal downstream.
    if (!((float)d2 >= 0.0f)) return;
    float d2f = (float)d2;

    uint64_t pk = pack_dist_face(d2f, f);
    atomicMin(reinterpret_cast<unsigned long long*>(&best_packed[v]),
              (unsigned long long)pk);
}

__global__ void k_pt_recover_sd_normal(
    int num_query_verts,
    const Scalar* __restrict__ query_pos,
    const Scalar* __restrict__ mesh_pos,
    const int* __restrict__ mesh_faces,
    const unsigned long long* __restrict__ best_packed,
    int sentinel_face_marker,
    float* __restrict__ signed_dist,                  // [N_q]
    float* __restrict__ normal,                       // [N_q, 3]
    int* __restrict__ best_face_id)                   // [N_q] (-1 if none)
{
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= num_query_verts) return;

    uint64_t pk = best_packed[v];
    if (pk == SENTINEL_PACK) {
        signed_dist[v] = INFINITY;
        normal[v * 3 + 0] = 0.0f;
        normal[v * 3 + 1] = 0.0f;
        normal[v * 3 + 2] = 0.0f;
        best_face_id[v] = sentinel_face_marker;
        return;
    }

    float d2; int f;
    unpack_dist_face(pk, d2, f);

    Vec3 p(&query_pos[v * 3]);
    int t0 = mesh_faces[f * 3 + 0];
    int t1 = mesh_faces[f * 3 + 1];
    int t2 = mesh_faces[f * 3 + 2];
    Vec3 a(&mesh_pos[t0 * 3]);
    Vec3 b(&mesh_pos[t1 * 3]);
    Vec3 c(&mesh_pos[t2 * 3]);

    // Closest FEATURE, not just the face plane (fix M6). Recompute the winning
    // face's point-triangle feature, take the exact closest point q, and use
    // (p - q) for both magnitude and direction. This makes the magnitude match
    // the exact unsigned distance even when the closest feature is an edge or
    // vertex (the old dot(p-a, face_normal) reported the larger plane distance
    // and a face-normal direction near convex edges/corners).
    PointTriangleDistanceType dt = point_triangle_distance_type(p, a, b, c);
    Vec3 q = point_triangle_closest_point(p, a, b, c, dt);
    Vec3 diff = p - q;
    float dist = sqrtf(fmaxf((float)diff.squaredNorm(), 0.0f));

    // Sign from the face's CCW outward normal: positive outside, negative inside.
    Vec3 nf = (b - a).cross(c - a);
    float nfl = sqrtf(fmaxf((float)nf.squaredNorm(), 1e-30f));
    Vec3 nf_hat(nf.x / nfl, nf.y / nfl, nf.z / nfl);
    float s = (diff.dot(nf_hat) >= 0.0f) ? 1.0f : -1.0f;

    signed_dist[v] = s * dist;
    // Unit outward normal = direction to the point, flipped outward when inside.
    Vec3 out_n = (dist > 1e-12f)
        ? Vec3(diff.x * (s / dist), diff.y * (s / dist), diff.z * (s / dist))
        : nf_hat;   // exactly on the surface: fall back to the face normal
    normal[v * 3 + 0] = out_n.x;
    normal[v * 3 + 1] = out_n.y;
    normal[v * 3 + 2] = out_n.z;
    best_face_id[v] = f;
}

}  // anonymous namespace

// ───────────────────────── Public C++ entries ─────────────────────────

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> compute_pt_signed_distance(
    torch::Tensor query_pos,
    torch::Tensor mesh_pos,
    torch::Tensor mesh_faces,
    torch::Tensor pairs,
    int num_query_verts)
{
    TORCH_CHECK(query_pos.is_cuda() && mesh_pos.is_cuda()
                && mesh_faces.is_cuda() && pairs.is_cuda(),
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

    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(query_pos.device());
    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(query_pos.device());
    auto opts_u64 = torch::TensorOptions().dtype(torch::kInt64).device(query_pos.device());

    auto signed_dist = torch::empty({num_query_verts}, opts_f32);
    auto normal = torch::empty({num_query_verts, 3}, opts_f32);
    auto best_face_id = torch::empty({num_query_verts}, opts_i32);

    // Sentinel pack: pretend it's a int64 = -1 so atomicMin starts unbounded.
    // We use float bits ordering of +inf in the high 32 bits.
    auto best_packed = torch::full({num_query_verts}, -1, opts_u64);

    int M = static_cast<int>(pairs.size(0));
    if (M > 0) {
        int block = 128;
        int grid_pair = (M + block - 1) / block;
        k_pt_closest_face<<<grid_pair, block>>>(
            M,
            query_pos.data_ptr<Scalar>(),
            mesh_pos.data_ptr<Scalar>(),
            mesh_faces.data_ptr<int>(),
            pairs.data_ptr<int>(),
            reinterpret_cast<unsigned long long*>(best_packed.data_ptr<int64_t>()));
        CHECK_KERNEL_ERROR();
    }

    int block = 128;
    int grid_v = (num_query_verts + block - 1) / block;
    k_pt_recover_sd_normal<<<grid_v, block>>>(
        num_query_verts,
        query_pos.data_ptr<Scalar>(),
        mesh_pos.data_ptr<Scalar>(),
        mesh_faces.data_ptr<int>(),
        reinterpret_cast<const unsigned long long*>(best_packed.data_ptr<int64_t>()),
        -1,
        signed_dist.data_ptr<float>(),
        normal.data_ptr<float>(),
        best_face_id.data_ptr<int>());
    CHECK_KERNEL_ERROR();

    return std::make_tuple(signed_dist, normal, best_face_id);
}

}  // namespace cuda_sim
