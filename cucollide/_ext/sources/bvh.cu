#include "bvh.cuh"
#include <cub/cub.cuh>
#include <cstdint>
#include <algorithm>

namespace cuda_sim {

namespace {

__device__ __forceinline__ uint32_t morton3D(float x, float y, float z) {
    x = fminf(fmaxf(x * 1024.0f, 0.0f), 1023.0f);
    y = fminf(fmaxf(y * 1024.0f, 0.0f), 1023.0f);
    z = fminf(fmaxf(z * 1024.0f, 0.0f), 1023.0f);
    uint32_t xx = expandBits((uint32_t)x);
    uint32_t yy = expandBits((uint32_t)y);
    uint32_t zz = expandBits((uint32_t)z);
    return xx * 4 + yy * 2 + zz;
}

__device__ __forceinline__ uint64_t mergeIdx(const uint32_t code, const uint32_t idx) {
    return ((uint64_t)code << 32ULL) | (uint64_t)idx;
}

__device__ __forceinline__ int commonUpperBits(const uint64_t lhs, const uint64_t rhs) {
    return ::__clzll(lhs ^ rhs);
}

__device__ inline int2 determineRange(const uint32_t* mortonCodes, const int numObjs, int idx) {
    if (idx == 0) return make_int2(0, numObjs - 1);

    const uint64_t selfCode = mergeIdx(mortonCodes[idx], idx);
    const int lDelta = commonUpperBits(selfCode, mergeIdx(mortonCodes[idx - 1], idx - 1));
    const int rDelta = commonUpperBits(selfCode, mergeIdx(mortonCodes[idx + 1], idx + 1));

    const int d = (rDelta > lDelta) ? 1 : -1;
    const int minDelta = min(lDelta, rDelta);

    int lMax = 2;
    int i;
    while (true) {
        i = idx + d * lMax;
        if (i < 0 || i >= numObjs) break;
        if (commonUpperBits(selfCode, mergeIdx(mortonCodes[i], i)) <= minDelta) break;
        lMax <<= 1;
    }

    int t = lMax >> 1;
    int l = 0;
    while (t > 0) {
        i = idx + (l + t) * d;
        if (i >= 0 && i < numObjs) {
            if (commonUpperBits(selfCode, mergeIdx(mortonCodes[i], i)) > minDelta) l += t;
        }
        t >>= 1;
    }

    int jdx = idx + l * d;
    if (d < 0) { int tmp = idx; idx = jdx; jdx = tmp; }
    return make_int2(idx, jdx);
}

__device__ inline uint32_t findSplit(const uint32_t* mortonCodes, const int first, const int last) {
    const uint64_t firstCode = mergeIdx(mortonCodes[first], first);
    const uint64_t lastCode = mergeIdx(mortonCodes[last], last);
    if (firstCode == lastCode) return (first + last) >> 1;

    const int deltaNode = commonUpperBits(firstCode, lastCode);

    int split = first;
    int stride = last - first;
    do {
        stride = (stride + 1) >> 1;
        int middle = split + stride;
        if (middle < last) {
            if (commonUpperBits(firstCode, mergeIdx(mortonCodes[middle], middle)) > deltaNode) {
                split = middle;
            }
        }
    } while (stride > 1);

    return split;
}

__global__ void k_ComputeFaceAABBs(int num_faces,
                                   const Scalar* __restrict__ pos,
                                   const Scalar* __restrict__ pos_pred,
                                   const int* __restrict__ indices,
                                   AABBf* face_aabbs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_faces) return;

    int i0 = indices[idx*3+0], i1 = indices[idx*3+1], i2 = indices[idx*3+2];

    Scalar px[6] = {pos[i0*3], pos[i1*3], pos[i2*3], pos_pred[i0*3], pos_pred[i1*3], pos_pred[i2*3]};
    Scalar py[6] = {pos[i0*3+1], pos[i1*3+1], pos[i2*3+1], pos_pred[i0*3+1], pos_pred[i1*3+1], pos_pred[i2*3+1]};
    Scalar pz[6] = {pos[i0*3+2], pos[i1*3+2], pos[i2*3+2], pos_pred[i0*3+2], pos_pred[i1*3+2], pos_pred[i2*3+2]};

    AABBf box;
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        box.min_x = fminf(box.min_x, (float)px[i]);
        box.min_y = fminf(box.min_y, (float)py[i]);
        box.min_z = fminf(box.min_z, (float)pz[i]);
        box.max_x = fmaxf(box.max_x, (float)px[i]);
        box.max_y = fmaxf(box.max_y, (float)py[i]);
        box.max_z = fmaxf(box.max_z, (float)pz[i]);
    }

    float margin = 1e-4f;
    box.min_x -= margin; box.min_y -= margin; box.min_z -= margin;
    box.max_x += margin; box.max_y += margin; box.max_z += margin;
    face_aabbs[idx] = box;
}

__global__ void k_ComputeMortonCodes(int num_faces,
                                     const AABBf* __restrict__ face_aabbs,
                                     uint32_t* __restrict__ morton_codes,
                                     uint32_t* __restrict__ object_indices,
                                     const AABBf* __restrict__ d_scene_aabb) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_faces) return;

    AABBf box = face_aabbs[idx];
    float cx = (box.min_x + box.max_x) * 0.5f;
    float cy = (box.min_y + box.max_y) * 0.5f;
    float cz = (box.min_z + box.max_z) * 0.5f;

    float scene_min_x = d_scene_aabb->min_x;
    float scene_min_y = d_scene_aabb->min_y;
    float scene_min_z = d_scene_aabb->min_z;

    float extent_x = d_scene_aabb->max_x - scene_min_x;
    float extent_y = d_scene_aabb->max_y - scene_min_y;
    float extent_z = d_scene_aabb->max_z - scene_min_z;

    float dx = (extent_x > 1e-6f) ? (1.0f / extent_x) : 0.0f;
    float dy = (extent_y > 1e-6f) ? (1.0f / extent_y) : 0.0f;
    float dz = (extent_z > 1e-6f) ? (1.0f / extent_z) : 0.0f;

    float nx = (cx - scene_min_x) * dx;
    float ny = (cy - scene_min_y) * dy;
    float nz = (cz - scene_min_z) * dz;

    morton_codes[idx] = morton3D(nx, ny, nz);
    object_indices[idx] = (uint32_t)idx;
}

__global__ void k_BuildBVHInternal(int num_objects,
                                   BVHNode64* __restrict__ nodes,
                                   uint32_t* __restrict__ leafParents,
                                   const uint32_t* __restrict__ mortonCodes) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_objects - 1) return;

    int2 range = determineRange(mortonCodes, num_objects, tid);
    nodes[tid].fence = (tid == range.x) ? range.y : range.x;

    int gamma = findSplit(mortonCodes, range.x, range.y);

    if (range.x == gamma) {
        leafParents[gamma] = (uint32_t)tid;
        nodes[tid].leftIdx = gamma | 0x80000000u;
    } else {
        nodes[gamma].parentIdx = (uint32_t)tid;
        nodes[tid].leftIdx = gamma;
    }

    if (range.y == gamma + 1) {
        leafParents[gamma + 1] = (uint32_t)tid | 0x80000000u;
        nodes[tid].rightIdx = (gamma + 1) | 0x80000000u;
    } else {
        nodes[gamma + 1].parentIdx = (uint32_t)tid | 0x80000000u;
        nodes[tid].rightIdx = gamma + 1;
    }
}

__global__ void k_MergeUp(int num_objects,
                          BVHNode64* __restrict__ nodes,
                          const uint32_t* __restrict__ leafParents,
                          const AABBf* __restrict__ aabbs,
                          const uint32_t* __restrict__ objIDs,
                          int* __restrict__ flags) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_objects) return;

    int depth = 1;
    AABBf last = aabbs[objIDs[tid]];
    uint32_t parent = leafParents[tid];

    while (true) {
        int isRight = (parent & 0x80000000u) != 0;
        parent = parent & 0x7FFFFFFFu;

        volatile float* dst = (volatile float*)&nodes[parent].bounds[isRight];
        dst[0] = last.min_x; dst[1] = last.min_y; dst[2] = last.min_z;
        dst[3] = last.max_x; dst[4] = last.max_y; dst[5] = last.max_z;

        __threadfence();

        int otherDepth = atomicMax(flags + parent, depth);
        if (otherDepth == 0) return;

        if (isRight) depth = max(depth + 1, otherDepth);
        else depth = max(depth, otherDepth + 1);

        if (parent == 0) {
            flags[0] = depth;
            return;
        }

        AABBf sibling;
        volatile float* src = (volatile float*)&nodes[parent].bounds[1 - isRight];
        sibling.min_x = src[0]; sibling.min_y = src[1]; sibling.min_z = src[2];
        sibling.max_x = src[3]; sibling.max_y = src[4]; sibling.max_z = src[5];

        last.absorb(sibling);
        parent = nodes[parent].parentIdx;
    }
}

}  // anonymous namespace

BVH::BVH() {}

BVH::~BVH() {
    if (d_nodes_) cudaFree(d_nodes_);
    if (d_leafParents_) cudaFree(d_leafParents_);
    if (d_primitive_aabbs_) cudaFree(d_primitive_aabbs_);
    if (d_morton_codes_) cudaFree(d_morton_codes_);
    if (d_morton_codes_sorted_) cudaFree(d_morton_codes_sorted_);
    if (d_objIDs_) cudaFree(d_objIDs_);
    if (d_sorted_objIDs_) cudaFree(d_sorted_objIDs_);
    if (d_flags_) cudaFree(d_flags_);
    if (d_scene_aabb_buffer_) cudaFree(d_scene_aabb_buffer_);
    if (d_cub_temp_) cudaFree(d_cub_temp_);
}

void BVH::init(int max_primitives) {
    max_primitives_ = max_primitives;

    int numInternalNodes = std::max(1, max_primitives - 1);

    CUDA_CHECK(cudaMalloc((void**)&d_nodes_, numInternalNodes * sizeof(BVHNode64)));
    CUDA_CHECK(cudaMalloc((void**)&d_leafParents_, max_primitives * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc((void**)&d_primitive_aabbs_, max_primitives * sizeof(AABBf)));
    CUDA_CHECK(cudaMalloc((void**)&d_morton_codes_, max_primitives * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc((void**)&d_morton_codes_sorted_, max_primitives * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc((void**)&d_objIDs_, max_primitives * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc((void**)&d_sorted_objIDs_, max_primitives * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc((void**)&d_flags_, numInternalNodes * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void**)&d_scene_aabb_buffer_, sizeof(AABBf)));

    size_t temp_sort_bytes = 0;
    cub::DeviceRadixSort::SortPairs(nullptr, temp_sort_bytes,
                                    d_morton_codes_, d_morton_codes_sorted_,
                                    d_objIDs_, d_sorted_objIDs_, max_primitives);

    size_t temp_reduce_bytes = 0;
    cub::DeviceReduce::Reduce(nullptr, temp_reduce_bytes,
                              d_primitive_aabbs_, d_scene_aabb_buffer_,
                              max_primitives, AABBReduceOpFunctor(), AABBf());

    cub_temp_bytes_ = std::max(temp_sort_bytes, temp_reduce_bytes);
    CUDA_CHECK(cudaMalloc((void**)&d_cub_temp_, cub_temp_bytes_));
}

void BVH::build(const Scalar* d_pos, const Scalar* d_pos_pred, int num_verts,
                const int* d_indices, int num_faces) {
    last_num_faces_ = num_faces;

    if (num_faces <= 1) {
        max_stack_size_ = 1;
        // Even with one face, populate scene AABB so getSceneAABB() is meaningful.
        if (num_faces == 1) {
            int blockSize = 256;
            int numBlocks = (num_faces + blockSize - 1) / blockSize;
            k_ComputeFaceAABBs<<<numBlocks, blockSize>>>(num_faces, d_pos, d_pos_pred, d_indices, d_primitive_aabbs_);
            cub::DeviceReduce::Reduce(d_cub_temp_, cub_temp_bytes_,
                                      d_primitive_aabbs_, d_scene_aabb_buffer_,
                                      num_faces, AABBReduceOpFunctor(), AABBf());
            CHECK_KERNEL_ERROR();
        }
        return;
    }

    int blockSize = 256;
    int numBlocks = (num_faces + blockSize - 1) / blockSize;
    int internalBlocks = (num_faces - 1 + blockSize - 1) / blockSize;

    k_ComputeFaceAABBs<<<numBlocks, blockSize>>>(num_faces, d_pos, d_pos_pred, d_indices, d_primitive_aabbs_);

    cub::DeviceReduce::Reduce(d_cub_temp_, cub_temp_bytes_,
                              d_primitive_aabbs_, d_scene_aabb_buffer_,
                              num_faces, AABBReduceOpFunctor(), AABBf());

    k_ComputeMortonCodes<<<numBlocks, blockSize>>>(num_faces, d_primitive_aabbs_,
                                                   d_morton_codes_, d_objIDs_,
                                                   d_scene_aabb_buffer_);

    cub::DeviceRadixSort::SortPairs(d_cub_temp_, cub_temp_bytes_,
                                    d_morton_codes_, d_morton_codes_sorted_,
                                    d_objIDs_, d_sorted_objIDs_, num_faces);

    CUDA_CHECK(cudaMemset(d_flags_, 0, (num_faces - 1) * sizeof(int)));

    k_BuildBVHInternal<<<internalBlocks, blockSize>>>(num_faces, d_nodes_, d_leafParents_, d_morton_codes_sorted_);

    k_MergeUp<<<numBlocks, blockSize>>>(num_faces, d_nodes_, d_leafParents_,
                                        d_primitive_aabbs_, d_sorted_objIDs_, d_flags_);

    CUDA_CHECK(cudaMemcpy(&max_stack_size_, d_flags_, sizeof(int), cudaMemcpyDeviceToHost));
    if (max_stack_size_ < 1) max_stack_size_ = 1;
    CHECK_KERNEL_ERROR();
}

AABBf BVH::getSceneAABB() const {
    AABBf host;
    if (d_scene_aabb_buffer_ == nullptr || last_num_faces_ <= 0) return host;
    CUDA_CHECK(cudaMemcpy(&host, d_scene_aabb_buffer_, sizeof(AABBf), cudaMemcpyDeviceToHost));
    return host;
}

}  // namespace cuda_sim
