// Closest-point + signed distance per cloth vertex.
//
// Two-pass design:
//   Pass 1 (k_pt_closest_face): each pair (cloth_v, collider_f) atomicMin's a
//     packed uint64 = (float_bits(d²) << 32) | face_id  into best_packed[v].
//     For non-negative floats, IEEE-754 bit ordering matches numerical order,
//     so atomicMin selects the pair with smallest d² (tiebreaker: lower
//     face_id). Vertices with no pair retain the sentinel ``UINT64_MAX``.
//
//   Pass 2 (k_pt_recover_sd_normal): per cloth vertex, unpack the winning
//     face_id, recompute the face's CCW outward normal and the cloth point's
//     signed distance to the face plane (positive outside, negative inside).
//     Vertices with no winning pair receive ``signed_dist = +inf`` and
//     ``normal = (0,0,0)``.
//
// Caller uses (signed_dist, normal) for active penetration recovery: pushing
// any cloth vertex with ``signed_dist < gamma_offset`` outward along ``normal``.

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
    const Scalar* __restrict__ garment_pos,
    const Scalar* __restrict__ collider_pos,
    const int* __restrict__ collider_faces,
    const int* __restrict__ pairs,
    unsigned long long* __restrict__ best_packed)   // [N_g] uint64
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
    // Skip NaN distances (e.g. a NaN collider vertex): fmaxf(NaN, 0) would
    // return 0 and this pair would win every atomicMin, writing NaN sd/normal
    // into healthy cloth positions downstream.
    if (!((float)d2 >= 0.0f)) return;
    float d2f = (float)d2;

    uint64_t pk = pack_dist_face(d2f, f);
    atomicMin(reinterpret_cast<unsigned long long*>(&best_packed[v]),
              (unsigned long long)pk);
}

__global__ void k_pt_recover_sd_normal(
    int num_garment_verts,
    const Scalar* __restrict__ garment_pos,
    const Scalar* __restrict__ collider_pos,
    const int* __restrict__ collider_faces,
    const unsigned long long* __restrict__ best_packed,
    int sentinel_face_marker,
    float* __restrict__ signed_dist,                  // [N_g]
    float* __restrict__ normal,                       // [N_g, 3]
    int* __restrict__ best_face_id)                   // [N_g] (-1 if none)
{
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= num_garment_verts) return;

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

    Vec3 p(&garment_pos[v * 3]);
    int t0 = collider_faces[f * 3 + 0];
    int t1 = collider_faces[f * 3 + 1];
    int t2 = collider_faces[f * 3 + 2];
    Vec3 a(&collider_pos[t0 * 3]);
    Vec3 b(&collider_pos[t1 * 3]);
    Vec3 c(&collider_pos[t2 * 3]);

    // Face CCW outward normal.
    Vec3 e1 = b - a;
    Vec3 e2 = c - a;
    Vec3 n = e1.cross(e2);
    float n_len = sqrtf(fmaxf((float)n.squaredNorm(), 1e-30f));
    Vec3 n_hat(n.x / n_len, n.y / n_len, n.z / n_len);

    // Signed distance: dot(p - a, n_hat). Positive when p is on the +normal
    // side of the face plane (outside, for CCW outward orientation).
    Vec3 ap = p - a;
    float sd = ap.dot(n_hat);

    signed_dist[v] = sd;
    normal[v * 3 + 0] = n_hat.x;
    normal[v * 3 + 1] = n_hat.y;
    normal[v * 3 + 2] = n_hat.z;
    best_face_id[v] = f;
}

}  // anonymous namespace

// ───────────────────────── Public C++ entries ─────────────────────────

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> compute_pt_signed_distance(
    torch::Tensor garment_pos,
    torch::Tensor collider_pos,
    torch::Tensor collider_faces,
    torch::Tensor pairs,
    int num_garment_verts)
{
    TORCH_CHECK(garment_pos.is_cuda() && collider_pos.is_cuda()
                && collider_faces.is_cuda() && pairs.is_cuda(),
                "all tensors must be CUDA");
    TORCH_CHECK(garment_pos.scalar_type() == torch::kFloat32, "garment_pos must be float32");
    TORCH_CHECK(collider_pos.scalar_type() == torch::kFloat32, "collider_pos must be float32");
    TORCH_CHECK(collider_faces.scalar_type() == torch::kInt32, "collider_faces must be int32");
    TORCH_CHECK(pairs.scalar_type() == torch::kInt32, "pairs must be int32");
    TORCH_CHECK(num_garment_verts > 0, "num_garment_verts must be > 0");

    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(garment_pos.device());
    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(garment_pos.device());
    auto opts_u64 = torch::TensorOptions().dtype(torch::kInt64).device(garment_pos.device());

    auto signed_dist = torch::empty({num_garment_verts}, opts_f32);
    auto normal = torch::empty({num_garment_verts, 3}, opts_f32);
    auto best_face_id = torch::empty({num_garment_verts}, opts_i32);

    // Sentinel pack: pretend it's a int64 = -1 so atomicMin starts unbounded.
    // We use float bits ordering of +inf in the high 32 bits.
    auto best_packed = torch::full({num_garment_verts}, -1, opts_u64);

    int M = static_cast<int>(pairs.size(0));
    if (M > 0) {
        int block = 128;
        int grid_pair = (M + block - 1) / block;
        k_pt_closest_face<<<grid_pair, block>>>(
            M,
            garment_pos.data_ptr<Scalar>(),
            collider_pos.data_ptr<Scalar>(),
            collider_faces.data_ptr<int>(),
            pairs.data_ptr<int>(),
            reinterpret_cast<unsigned long long*>(best_packed.data_ptr<int64_t>()));
        CHECK_KERNEL_ERROR();
    }

    int block = 128;
    int grid_v = (num_garment_verts + block - 1) / block;
    k_pt_recover_sd_normal<<<grid_v, block>>>(
        num_garment_verts,
        garment_pos.data_ptr<Scalar>(),
        collider_pos.data_ptr<Scalar>(),
        collider_faces.data_ptr<int>(),
        reinterpret_cast<const unsigned long long*>(best_packed.data_ptr<int64_t>()),
        -1,
        signed_dist.data_ptr<float>(),
        normal.data_ptr<float>(),
        best_face_id.data_ptr<int>());
    CHECK_KERNEL_ERROR();

    return std::make_tuple(signed_dist, normal, best_face_id);
}

}  // namespace cuda_sim
