#include "aphelion/precision.hpp"
#include <type_traits>

namespace aphelion {
namespace {

__global__ void cast_f32_to_bf16_kernel(__nv_bfloat16* __restrict__ dst,
                                        const float* __restrict__ src,
                                        int64_t numel) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) dst[i] = __float2bfloat16_rn(src[i]);
}

__global__ void cast_bf16_to_f32_kernel(float* __restrict__ dst,
                                        const __nv_bfloat16* __restrict__ src,
                                        int64_t numel) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) dst[i] = __bfloat162float(src[i]);
}

__global__ void accum_bf16_to_f32_kernel(float* __restrict__ dst,
                                         const __nv_bfloat16* __restrict__ src,
                                         int64_t numel) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) dst[i] += __bfloat162float(src[i]);
}

__global__ void accum_f32_to_f32_kernel(float* __restrict__ dst,
                                        const float* __restrict__ src,
                                        int64_t numel) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) dst[i] += src[i];
}

} // namespace

void cast_f32_to_bf16(__nv_bfloat16* dst, const float* src, int64_t numel, cudaStream_t stream) {
    if (numel <= 0) return;
    unsigned int grid = static_cast<unsigned int>((numel + 255) / 256);
    cast_f32_to_bf16_kernel<<<grid, 256, 0, stream>>>(dst, src, numel);
    CUDA_CHECK(cudaGetLastError());
}

void cast_bf16_to_f32(float* dst, const __nv_bfloat16* src, int64_t numel, cudaStream_t stream) {
    if (numel <= 0) return;
    unsigned int grid = static_cast<unsigned int>((numel + 255) / 256);
    cast_bf16_to_f32_kernel<<<grid, 256, 0, stream>>>(dst, src, numel);
    CUDA_CHECK(cudaGetLastError());
}

void accum_bf16_to_f32(float* dst, const __nv_bfloat16* src, int64_t numel, cudaStream_t stream) {
    if (numel <= 0) return;
    unsigned int grid = static_cast<unsigned int>((numel + 255) / 256);
    accum_bf16_to_f32_kernel<<<grid, 256, 0, stream>>>(dst, src, numel);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

// A non-template `if constexpr` still type-checks the discarded branch, so the
// scalar dispatch has to sit in a template to keep the bf16 branch uninstantiated.
template <typename T>
void cast_f32_to_scalar_impl(T* dst, const float* src, int64_t numel, cudaStream_t stream) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        cast_f32_to_bf16(dst, src, numel, stream);
    } else {
        if (dst != src && numel > 0) {
            CUDA_CHECK(cudaMemcpyAsync(dst, src, static_cast<size_t>(numel) * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream));
        }
    }
}

template <typename T>
void accum_scalar_to_f32_impl(float* dst, const T* src, int64_t numel, cudaStream_t stream) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        accum_bf16_to_f32(dst, src, numel, stream);
    } else {
        if (numel <= 0) return;
        unsigned int grid = static_cast<unsigned int>((numel + 255) / 256);
        accum_f32_to_f32_kernel<<<grid, 256, 0, stream>>>(dst, src, numel);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace

void cast_f32_to_scalar(scalar_t* dst, const float* src, int64_t numel, cudaStream_t stream) {
    cast_f32_to_scalar_impl(dst, src, numel, stream);
}

void accum_scalar_to_f32(float* dst, const scalar_t* src, int64_t numel, cudaStream_t stream) {
    accum_scalar_to_f32_impl(dst, src, numel, stream);
}

} // namespace aphelion