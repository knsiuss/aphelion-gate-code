#pragma once

#include "aphelion/cuda_utils.hpp"
#include <cstdint>

namespace aphelion {

#ifdef __CUDACC__

__device__ __forceinline__ float to_f32(float x) { return x; }
__device__ __forceinline__ float to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float to_f32(__half x) { return __half2float(x); }

template <typename T>
__device__ __forceinline__ T from_f32(float x);

template <>
__device__ __forceinline__ float from_f32<float>(float x) { return x; }

template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float x) {
    return __float2bfloat16_rn(x);
}

template <>
__device__ __forceinline__ __half from_f32<__half>(float x) {
    return __float2half_rn(x);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, offset));
    }
    return val;
}

__device__ __forceinline__ void atomic_add_scalar(float* dst, float val) {
    atomicAdd(dst, val);
}

__device__ __forceinline__ void atomic_add_scalar(__nv_bfloat16* dst, __nv_bfloat16 val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    atomicAdd(dst, val);
#else
    uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
    unsigned int* base = reinterpret_cast<unsigned int*>(addr & ~3ULL);
    bool hi = (addr & 2ULL) != 0;
    unsigned int old_w = *base, assumed;
    do {
        assumed = old_w;
        unsigned short raw = hi ? static_cast<unsigned short>(assumed >> 16)
                                : static_cast<unsigned short>(assumed & 0xffffu);
        __nv_bfloat16 cur = *reinterpret_cast<__nv_bfloat16*>(&raw);
        __nv_bfloat16 nxt = __float2bfloat16_rn(__bfloat162float(cur) + __bfloat162float(val));
        unsigned short nxt_raw = *reinterpret_cast<unsigned short*>(&nxt);
        unsigned int new_w = hi ? ((assumed & 0x0000ffffu) | (static_cast<unsigned int>(nxt_raw) << 16))
                                : ((assumed & 0xffff0000u) | static_cast<unsigned int>(nxt_raw));
        old_w = atomicCAS(base, assumed, new_w);
    } while (assumed != old_w);
#endif
}

__device__ __forceinline__ void atomic_add_scalar(__half* dst, __half val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    atomicAdd(dst, val);
#else
    uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
    unsigned int* base = reinterpret_cast<unsigned int*>(addr & ~3ULL);
    bool hi = (addr & 2ULL) != 0;
    unsigned int old_w = *base, assumed;
    do {
        assumed = old_w;
        unsigned short raw = hi ? static_cast<unsigned short>(assumed >> 16)
                                : static_cast<unsigned short>(assumed & 0xffffu);
        __half cur = *reinterpret_cast<__half*>(&raw);
        __half nxt = __float2half_rn(__half2float(cur) + __half2float(val));
        unsigned short nxt_raw = *reinterpret_cast<unsigned short*>(&nxt);
        unsigned int new_w = hi ? ((assumed & 0x0000ffffu) | (static_cast<unsigned int>(nxt_raw) << 16))
                                : ((assumed & 0xffff0000u) | static_cast<unsigned int>(nxt_raw));
        old_w = atomicCAS(base, assumed, new_w);
    } while (assumed != old_w);
#endif
}

#endif // __CUDACC__

void cast_f32_to_bf16(__nv_bfloat16* dst, const float* src, int64_t numel,
                      cudaStream_t stream = nullptr);

void cast_bf16_to_f32(float* dst, const __nv_bfloat16* src, int64_t numel,
                      cudaStream_t stream = nullptr);

void accum_bf16_to_f32(float* dst, const __nv_bfloat16* src, int64_t numel,
                       cudaStream_t stream = nullptr);

void cast_f32_to_fp16(__half* dst, const float* src, int64_t numel,
                      cudaStream_t stream = nullptr);

void cast_fp16_to_f32(float* dst, const __half* src, int64_t numel,
                      cudaStream_t stream = nullptr);

void accum_fp16_to_f32(float* dst, const __half* src, int64_t numel,
                       cudaStream_t stream = nullptr);

// Generic dispatch: no-op copy when scalar_t == float, cast when scalar_t is FP16/BF16
void cast_f32_to_scalar(scalar_t* dst, const float* src, int64_t numel,
                        cudaStream_t stream = nullptr);

void cast_scalar_to_f32(float* dst, const scalar_t* src, int64_t numel,
                        cudaStream_t stream = nullptr);

void accum_scalar_to_f32(float* dst, const scalar_t* src, int64_t numel,
                         cudaStream_t stream = nullptr);

void add_residual(scalar_t* dst, const scalar_t* a, const scalar_t* b,
                  int64_t numel, cudaStream_t stream = nullptr);

void init_normal_f32(float* dst, int64_t numel, float std, uint64_t seed,
                     cudaStream_t stream = nullptr);

void fill_const_f32(float* dst, int64_t numel, float val,
                    cudaStream_t stream = nullptr);

} // namespace aphelion
