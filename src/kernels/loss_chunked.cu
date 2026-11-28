#include "aphelion/kernels.hpp"
#include <cfloat>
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

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, offset));
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void compute_logits_kernel(float* __restrict__ logits,
                                      const scalar_t* __restrict__ h,
                                      const scalar_t* __restrict__ w_emb,
                                      int64_t row_start, int64_t rows,
                                      int64_t D, int64_t V) {
    int64_t r = blockIdx.x;
    int64_t v = blockIdx.y;
    if (r >= rows || v >= V) return;

    const scalar_t* h_ptr = h + (row_start + r) * D;
    const scalar_t* w_ptr = w_emb + v * D;

    float sum = 0.0f;
    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
        sum += to_f32(h_ptr[d]) * to_f32(w_ptr[d]);
    }
    float total = warp_reduce_sum(sum);
    if (threadIdx.x == 0) {
        logits[r * V + v] = total;
    }
}

__global__ void ce_loss_and_dlogits_kernel(float* __restrict__ logits,
                                           float* __restrict__ loss_acc,
                                           const int32_t* __restrict__ targets,
                                           int64_t row_start, int64_t rows,
                                           int64_t V, float inv_total_rows) {
    __shared__ float s_buf[32];
    int64_t r = blockIdx.x;
    if (r >= rows) return;

    float* row_logits = logits + r * V;
    int32_t tgt = targets[row_start + r];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;

    float local_max = -FLT_MAX;
    for (int64_t v = threadIdx.x; v < V; v += blockDim.x) {
        local_max = fmaxf(local_max, row_logits[v]);
    }
    local_max = warp_reduce_max(local_max);
    if (lane == 0) s_buf[wid] = local_max;
    __syncthreads();

    float max_val = -FLT_MAX;
    if (wid == 0) {
        float m = (lane < nwarps) ? s_buf[lane] : -FLT_MAX;
        max_val = warp_reduce_max(m);
        if (lane == 0) s_buf[0] = max_val;
    }
    __syncthreads();
    max_val = s_buf[0];

    float local_sum = 0.0f;
    for (int64_t v = threadIdx.x; v < V; v += blockDim.x) {
        local_sum += expf(row_logits[v] - max_val);
    }
    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0) s_buf[wid] = local_sum;
    __syncthreads();

    float sum_exp = 0.0f;
    if (wid == 0) {
        float s = (lane < nwarps) ? s_buf[lane] : 0.0f;
        sum_exp = warp_reduce_sum(s);
        if (lane == 0) s_buf[0] = sum_exp;
    }
    __syncthreads();
    sum_exp = s_buf[0];

    float inv_sum = 1.0f / sum_exp;
    float log_prob_tgt = (row_logits[tgt] - max_val) - logf(sum_exp);
    if (threadIdx.x == 0) {
        atomicAdd(loss_acc, -log_prob_tgt * inv_total_rows);
    }

    for (int64_t v = threadIdx.x; v < V; v += blockDim.x) {
        float p = expf(row_logits[v] - max_val) * inv_sum;
        float grad = (p - ((v == tgt) ? 1.0f : 0.0f)) * inv_total_rows;
        row_logits[v] = grad;
    }
}

__global__ void logits_backward_kernel(scalar_t* __restrict__ d_h,
                                       float* __restrict__ d_w_emb,
                                       const float* __restrict__ d_logits,
                                       const scalar_t* __restrict__ h,
                                       const scalar_t* __restrict__ w_emb,
                                       int64_t row_start, int64_t rows,
                                       int64_t D, int64_t V) {
    int64_t r = blockIdx.x;
    if (r >= rows) return;

    const float* dl_row = d_logits + r * V;
    const scalar_t* h_row = h + (row_start + r) * D;
    scalar_t* dh_row = d_h + (row_start + r) * D;

    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
        float h_val = to_f32(h_row[d]);
        float dh_val = 0.0f;
        for (int64_t v = 0; v < V; ++v) {
            float dl = dl_row[v];
            dh_val += dl * to_f32(w_emb[v * D + d]);
            atomicAdd(&d_w_emb[v * D + d], dl * h_val);
        }
        dh_row[d] = from_f32<scalar_t>(dh_val);
    }
}

} // namespace

void chunked_ce_forward_backward(float* loss_out, scalar_t* d_h, float* d_w_emb,
                                 float* logits_scratch, const scalar_t* h,
                                 const scalar_t* w_emb, const int32_t* targets,
                                 int64_t N, int64_t D, int64_t V,
                                 int64_t chunk_rows, cudaStream_t stream) {
    CUDA_CHECK(cudaMemsetAsync(loss_out, 0, sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(d_w_emb, 0, static_cast<size_t>(V * D) * sizeof(float), stream));

    float inv_n = 1.0f / static_cast<float>(N);
    for (int64_t start = 0; start < N; start += chunk_rows) {
        int64_t rows = (start + chunk_rows <= N) ? chunk_rows : (N - start);

        dim3 grid_logits(static_cast<unsigned int>(rows), static_cast<unsigned int>(V));
        compute_logits_kernel<<<grid_logits, 32, 0, stream>>>(
            logits_scratch, h, w_emb, start, rows, D, V);
        CUDA_CHECK(cudaGetLastError());

        ce_loss_and_dlogits_kernel<<<static_cast<unsigned int>(rows), 128, 0, stream>>>(
            logits_scratch, loss_out, targets, start, rows, V, inv_n);
        CUDA_CHECK(cudaGetLastError());

        logits_backward_kernel<<<static_cast<unsigned int>(rows), 128, 0, stream>>>(
            d_h, d_w_emb, logits_scratch, h, w_emb, start, rows, D, V);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace aphelion