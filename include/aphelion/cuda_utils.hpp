#pragma once

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace aphelion {

#if defined(APHELION_BF16) && defined(APHELION_FP16)
#error "APHELION_BF16 and APHELION_FP16 are mutually exclusive"
#endif

#ifdef APHELION_BF16
using scalar_t = __nv_bfloat16;
constexpr bool kUseBf16 = true;
constexpr bool kUseFp16 = false;
constexpr bool kUseLowPrec = true;
#elif defined(APHELION_FP16)
using scalar_t = __half;
constexpr bool kUseBf16 = false;
constexpr bool kUseFp16 = true;
constexpr bool kUseLowPrec = true;
#else
using scalar_t = float;
constexpr bool kUseBf16 = false;
constexpr bool kUseFp16 = false;
constexpr bool kUseLowPrec = false;
#endif

constexpr size_t kAlignBytes = 256;

constexpr size_t align_up(size_t n, size_t align = kAlignBytes) {
    return (n + align - 1) & ~(align - 1);
}

#define CUDA_CHECK(expr)                                                        \
    do {                                                                        \
        cudaError_t err__ = (expr);                                             \
        if (err__ != cudaSuccess) {                                             \
            std::fprintf(stderr, "[CUDA ERROR] %s:%d: %s\n", __FILE__,          \
                         __LINE__, cudaGetErrorString(err__));                  \
            std::exit(EXIT_FAILURE);                                            \
        }                                                                       \
    } while (0)

#define CUBLAS_CHECK(expr)                                                      \
    do {                                                                        \
        cublasStatus_t st__ = (expr);                                           \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                    \
            std::fprintf(stderr, "[cuBLASLt ERROR] %s:%d: status=%d\n",         \
                         __FILE__, __LINE__, static_cast<int>(st__));           \
            std::exit(EXIT_FAILURE);                                            \
        }                                                                       \
    } while (0)

} // namespace aphelion
