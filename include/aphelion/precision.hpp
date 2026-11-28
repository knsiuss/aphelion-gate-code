#pragma once

#include "aphelion/cuda_utils.hpp"
#include <cuda_bf16.h>
#include <cstdint>

namespace aphelion {

__device__ __forceinline__ float to_f32(float x) { return x; }
__device__ __forceinline__ float to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename T>
__device__ __forceinline__ T from_f32(float x);

template <>
__device__ __forceinline__ float from_f32<float>(float x) { return x; }

template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float x) {
    return __float2bfloat16_rn(x);
}

void cast_f32_to_bf16(__nv_bfloat16* dst, const float* src, int64_t numel,
                      cudaStream_t stream = nullptr);

void cast_bf16_to_f32(float* dst, const __nv_bfloat16* src, int64_t numel,
                      cudaStream_t stream = nullptr);

void accum_bf16_to_f32(float* dst, const __nv_bfloat16* src, int64_t numel,
                       cudaStream_t stream = nullptr);

// Generic dispatch: no-op copy when scalar_t == float, cast when scalar_t == __nv_bfloat16
void cast_f32_to_scalar(scalar_t* dst, const float* src, int64_t numel,
                        cudaStream_t stream = nullptr);

void accum_scalar_to_f32(float* dst, const scalar_t* src, int64_t numel,
                         cudaStream_t stream = nullptr);

} // namespace aphelion