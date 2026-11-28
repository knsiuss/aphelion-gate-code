#include "aphelion/kernels.hpp"
#include <cmath>

namespace aphelion {
namespace {

__device__ __forceinline__ float to_f32(float v) { return v; }

template <typename T>
__device__ __forceinline__ T from_f32(float v);

template <>
__device__ __forceinline__ float from_f32<float>(float v) { return v; }

#ifdef APHELION_BF16
__device__ __forceinline__ float to_f32(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float v) {
    return __float2bfloat16(v);
}
#endif

__global__ void swiglu_forward_kernel(scalar_t* __restrict__ out,
                                      const scalar_t* __restrict__ gate,
                                      const scalar_t* __restrict__ up,
                                      int64_t numel) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= numel) return;

    float g = to_f32(gate[i]);
    float u = to_f32(up[i]);
    float sig = 1.0f / (1.0f + expf(-g));
    out[i] = from_f32<scalar_t>(g * sig * u);
}

__global__ void swiglu_backward_kernel(scalar_t* __restrict__ d_gate,
                                       scalar_t* __restrict__ d_up,
                                       const scalar_t* __restrict__ d_out,
                                       const scalar_t* __restrict__ gate,
                                       const scalar_t* __restrict__ up,
                                       int64_t numel) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= numel) return;

    float g = to_f32(gate[i]);
    float u = to_f32(up[i]);
    float dy = to_f32(d_out[i]);

    float sig = 1.0f / (1.0f + expf(-g));
    float silu = g * sig;
    float d_silu = sig * (1.0f + g * (1.0f - sig));

    d_up[i] = from_f32<scalar_t>(dy * silu);
    d_gate[i] = from_f32<scalar_t>(dy * u * d_silu);
}

} // namespace

void swiglu_forward(scalar_t* out, const scalar_t* gate, const scalar_t* up,
                    int64_t numel, cudaStream_t stream) {
    constexpr int kBlockSize = 256;
    unsigned int grid = static_cast<unsigned int>((numel + kBlockSize - 1) / kBlockSize);
    swiglu_forward_kernel<<<grid, kBlockSize, 0, stream>>>(out, gate, up, numel);
    CUDA_CHECK(cudaGetLastError());
}

void swiglu_backward(scalar_t* d_gate, scalar_t* d_up, const scalar_t* d_out,
                     const scalar_t* gate, const scalar_t* up, int64_t numel,
                     cudaStream_t stream) {
    constexpr int kBlockSize = 256;
    unsigned int grid = static_cast<unsigned int>((numel + kBlockSize - 1) / kBlockSize);
    swiglu_backward_kernel<<<grid, kBlockSize, 0, stream>>>(
        d_gate, d_up, d_out, gate, up, numel);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace aphelion