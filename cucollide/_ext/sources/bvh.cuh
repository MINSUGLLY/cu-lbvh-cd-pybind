#pragma once
#include "cuda_common.cuh"
#include <cstdint>

namespace cuda_sim {

struct alignas(64) BVHNode64 {
    uint32_t parentIdx;
    uint32_t leftIdx;
    uint32_t rightIdx;
    uint32_t fence;
    AABBf bounds[2];
};

class BVH {
public:
    BVH();
    ~BVH();

    void init(int max_primitives);
    void build(const Scalar* d_pos, const Scalar* d_pos_pred,
               int num_verts, const int* d_indices, int num_faces);

    const BVHNode64* getNodes() const { return d_nodes_; }
    const uint32_t* getObjIDs() const { return d_sorted_objIDs_; }
    int getMaxStackSize() const { return max_stack_size_; }
    int getNumFaces() const { return last_num_faces_; }

    // Returns the scene AABB computed during the last build (host copy).
    AABBf getSceneAABB() const;

private:
    int max_primitives_ = 0;
    int max_stack_size_ = 1;
    int last_num_faces_ = 0;

    BVHNode64* d_nodes_ = nullptr;
    uint32_t* d_leafParents_ = nullptr;

    AABBf* d_primitive_aabbs_ = nullptr;
    uint32_t* d_morton_codes_ = nullptr;
    uint32_t* d_morton_codes_sorted_ = nullptr;
    uint32_t* d_objIDs_ = nullptr;
    uint32_t* d_sorted_objIDs_ = nullptr;

    void* d_cub_temp_ = nullptr;
    size_t cub_temp_bytes_ = 0;

    AABBf* d_scene_aabb_buffer_ = nullptr;
    int* d_flags_ = nullptr;
};

}  // namespace cuda_sim
