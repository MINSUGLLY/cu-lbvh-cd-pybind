#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <stdexcept>
#include <string>

namespace cuda_sim {

using Scalar = float;

struct AABBf {
    float min_x, min_y, min_z;
    float max_x, max_y, max_z;

    __host__ __device__ __forceinline__ AABBf()
        : min_x(INFINITY), min_y(INFINITY), min_z(INFINITY),
          max_x(-INFINITY), max_y(-INFINITY), max_z(-INFINITY) {}

    __host__ __device__ __forceinline__ void absorb(const AABBf& o) {
        min_x = fminf(min_x, o.min_x);
        min_y = fminf(min_y, o.min_y);
        min_z = fminf(min_z, o.min_z);
        max_x = fmaxf(max_x, o.max_x);
        max_y = fmaxf(max_y, o.max_y);
        max_z = fmaxf(max_z, o.max_z);
    }
};

struct AABBReduceOpFunctor {
    __host__ __device__ __forceinline__ AABBf operator()(const AABBf& a, const AABBf& b) const {
        AABBf out = a;
        out.absorb(b);
        return out;
    }
};

__host__ __device__ __forceinline__ uint32_t expandBits(uint32_t v) {
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    v = (v * 0x00000005u) & 0x49249249u;
    return v;
}

// Raise a C++ exception (pybind11 translates it to a Python RuntimeError)
// instead of std::abort()-ing the whole host process. A pip-installed library
// must never kill the user's interpreter (training job, notebook, server) on a
// recoverable CUDA error such as an out-of-memory cudaMalloc.
#define CUDA_CHECK(x) do {                                                     \
    cudaError_t _e = (x);                                                      \
    if (_e != cudaSuccess) {                                                   \
        throw std::runtime_error(std::string("CUDA error: ") +                \
            cudaGetErrorString(_e) + " at " __FILE__ ":" +                    \
            std::to_string(__LINE__));                                         \
    }                                                                          \
} while (0)

#define CHECK_KERNEL_ERROR() do {                                              \
    cudaError_t _e = cudaGetLastError();                                       \
    if (_e != cudaSuccess) {                                                   \
        throw std::runtime_error(std::string("CUDA kernel error: ") +         \
            cudaGetErrorString(_e) + " at " __FILE__ ":" +                    \
            std::to_string(__LINE__));                                         \
    }                                                                          \
} while (0)

}  // namespace cuda_sim
