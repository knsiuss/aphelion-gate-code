#include "aphelion/precision.hpp"
#include <cmath>
#include <type_traits>

namespace aphelion {
namespace {

template <typename T>
__global__ void cast_f32_to_lp_kernel(T* __restrict__ dst,
                                      const float* __restrict__ src,
                                      int64_t numel) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) dst[i] = from_f32<T>(src[i]);
}

template <typename T>
__global__ void cast_lp_to_f32_kernel(float* __restrict__ dst,
                                      const T* __restrict__ src,
                                      int64_t numel) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) dst[i] = to_f32(src[i]);
}

template <typename T>
__global__ void accum_lp_to_f32_kernel(float* __restrict__ dst,
                                       const T* __restrict__ src,
                                       int64_t numel) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) dst[i] += to_f32(src[i]);
}

__global__ void add_residual_kernel(scalar_t* __restrict__ dst,
                                    const scalar_t* __restrict__ a,
                                    const scalar_t* __restrict__ b,
                                    int64_t numel) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) dst[i] = from_f32<scalar_t>(to_f32(a[i]) + to_f32(b[i]));
}

__global__ void init_normal_kernel(float* __restrict__ dst, int64_t numel,
                                   float std, uint64_t seed) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= numel) return;
    uint64_t x = seed + static_cast<uint64_t>(i) * 2685821657736338717ULL;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    float u1 = ((x * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f);
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    float u2 = ((x * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f);
    dst[i] = sqrtf(-2.0f * logf(fmaxf(u1, 1e-7f))) * cosf(6.2831853f * u2) * std;
}

__global__ void fill_const_kernel(float* __restrict__ dst, int64_t numel, float val) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) dst[i] = val;
}

template <typename T>
void cast_f32_to_scalar_impl(T* dst, const float* src, int64_t numel, cudaStream_t stream) {
    if (numel <= 0) return;
    if constexpr (std::is_same_v<T, float>) {
        if (dst != src) {
            CUDA_CHECK(cudaMemcpyAsync(dst, src, static_cast<size_t>(numel) * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream));
        }
    } else {
        unsigned int grid = static_cast<unsigned int>((numel + 255) / 256);
        cast_f32_to_lp_kernel<<<grid, 256, 0, stream>>>(dst, src, numel);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <typename T>
void cast_scalar_to_f32_impl(float* dst, const T* src, int64_t numel, cudaStream_t stream) {
    if (numel <= 0) return;
    if constexpr (std::is_same_v<T, float>) {
        if (dst != src) {
            CUDA_CHECK(cudaMemcpyAsync(dst, src, static_cast<size_t>(numel) * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream));
        }
    } else {
        unsigned int grid = static_cast<unsigned int>((numel + 255) / 256);
        cast_lp_to_f32_kernel<<<grid, 256, 0, stream>>>(dst, src, numel);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <typename T>
void accum_scalar_to_f32_impl(float* dst, const T* src, int64_t numel, cudaStream_t stream) {
    if (numel <= 0) return;
    unsigned int grid = static_cast<unsigned int>((numel + 255) / 256);
    accum_lp_to_f32_kernel<<<grid, 256, 0, stream>>>(dst, src, numel);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void cast_f32_to_bf16(__nv_bfloat16* dst, const float* src, int64_t numel, cudaStream_t stream) {
    cast_f32_to_scalar_impl(dst, src, numel, stream);
}

void cast_bf16_to_f32(float* dst, const __nv_bfloat16* src, int64_t numel, cudaStream_t stream) {
    cast_scalar_to_f32_impl(dst, src, numel, stream);
}

void accum_bf16_to_f32(float* dst, const __nv_bfloat16* src, int64_t numel, cudaStream_t stream) {
    accum_scalar_to_f32_impl(dst, src, numel, stream);
}

void cast_f32_to_fp16(__half* dst, const float* src, int64_t numel, cudaStream_t stream) {
    cast_f32_to_scalar_impl(dst, src, numel, stream);
}

void cast_fp16_to_f32(float* dst, const __half* src, int64_t numel, cudaStream_t stream) {
    cast_scalar_to_f32_impl(dst, src, numel, stream);
}

void accum_fp16_to_f32(float* dst, const __half* src, int64_t numel, cudaStream_t stream) {
    accum_scalar_to_f32_impl(dst, src, numel, stream);
}

void cast_f32_to_scalar(scalar_t* dst, const float* src, int64_t numel, cudaStream_t stream) {
    cast_f32_to_scalar_impl(dst, src, numel, stream);
}

void cast_scalar_to_f32(float* dst, const scalar_t* src, int64_t numel, cudaStream_t stream) {
    cast_scalar_to_f32_impl(dst, src, numel, stream);
}

void accum_scalar_to_f32(float* dst, const scalar_t* src, int64_t numel, cudaStream_t stream) {
    accum_scalar_to_f32_impl(dst, src, numel, stream);
}

void add_residual(scalar_t* dst, const scalar_t* a, const scalar_t* b,
                  int64_t numel, cudaStream_t stream) {
    if (numel <= 0) return;
    unsigned int grid = static_cast<unsigned int>((numel + 255) / 256);
    add_residual_kernel<<<grid, 256, 0, stream>>>(dst, a, b, numel);
    CUDA_CHECK(cudaGetLastError());
}

void init_normal_f32(float* dst, int64_t numel, float std, uint64_t seed, cudaStream_t stream) {
    if (numel <= 0) return;
    unsigned int grid = static_cast<unsigned int>((numel + 255) / 256);
    init_normal_kernel<<<grid, 256, 0, stream>>>(dst, numel, std, seed);
    CUDA_CHECK(cudaGetLastError());
}

void fill_const_f32(float* dst, int64_t numel, float val, cudaStream_t stream) {
    if (numel <= 0) return;
    unsigned int grid = static_cast<unsigned int>((numel + 255) / 256);
    fill_const_kernel<<<grid, 256, 0, stream>>>(dst, numel, val);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace aphelion
