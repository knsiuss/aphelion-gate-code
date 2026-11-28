#include "aphelion/kernels.hpp"
#include <cfloat>
#include <cmath>

namespace aphelion {
namespace {

constexpr int kMaxElemsPerLane = 4; // Supports head dim D up to 128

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

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ void get_kv_bounds(int64_t t, int64_t T,
                                              int64_t prefix_len,
                                              int64_t window_size,
                                              int64_t& min_j, int64_t& max_j) {
    max_j = (t < prefix_len) ? (prefix_len - 1) : t;
    if (max_j >= T) max_j = T - 1;
    min_j = 0;
    if (window_size > 0 && t >= prefix_len) {
        int64_t w_start = t - window_size + 1;
        if (w_start > 0) min_j = w_start;
    }
}

__global__ void attention_forward_kernel(scalar_t* __restrict__ out,
                                         float* __restrict__ lse,
                                         const scalar_t* __restrict__ q,
                                         const scalar_t* __restrict__ k,
                                         const scalar_t* __restrict__ v,
                                         int64_t T, int64_t H_q, int64_t H_kv,
                                         int64_t D, int64_t prefix_len,
                                         int64_t window_size) {
    int64_t t = blockIdx.x;
    int64_t bh = blockIdx.y;
    int64_t b = bh / H_q;
    int64_t h_q = bh % H_q;
    int64_t h_kv = h_q / (H_q / H_kv);
    int lane = threadIdx.x;

    float scale = rsqrtf(static_cast<float>(D));
    const scalar_t* q_ptr = q + ((b * T + t) * H_q + h_q) * D;

    float q_reg[kMaxElemsPerLane], acc[kMaxElemsPerLane];
    int elems = 0;
    for (int64_t d = lane; d < D; d += 32) {
        q_reg[elems] = to_f32(q_ptr[d]);
        acc[elems] = 0.0f;
        ++elems;
    }

    int64_t min_j = 0, max_j = 0;
    get_kv_bounds(t, T, prefix_len, window_size, min_j, max_j);

    float m_i = -FLT_MAX, l_i = 0.0f;
    for (int64_t j = min_j; j <= max_j; ++j) {
        const scalar_t* k_ptr = k + ((b * T + j) * H_kv + h_kv) * D;
        const scalar_t* v_ptr = v + ((b * T + j) * H_kv + h_kv) * D;

        float dot = 0.0f;
        for (int e = 0; e < elems; ++e) dot += q_reg[e] * to_f32(k_ptr[lane + e * 32]);
        float score = warp_reduce_sum(dot) * scale;

        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float p = expf(score - m_new);

        l_i = l_i * alpha + p;
        for (int e = 0; e < elems; ++e) {
            acc[e] = acc[e] * alpha + p * to_f32(v_ptr[lane + e * 32]);
        }
        m_i = m_new;
    }

    scalar_t* out_ptr = out + ((b * T + t) * H_q + h_q) * D;
    float inv_l = 1.0f / l_i;
    for (int e = 0; e < elems; ++e) out_ptr[lane + e * 32] = from_f32<scalar_t>(acc[e] * inv_l);
    if (lane == 0) lse[bh * T + t] = m_i + logf(l_i);
}

__global__ void attention_bwd_dq_kernel(scalar_t* __restrict__ dq,
                                        float* __restrict__ delta_buf,
                                        const scalar_t* __restrict__ dout,
                                        const scalar_t* __restrict__ out,
                                        const scalar_t* __restrict__ q,
                                        const scalar_t* __restrict__ k,
                                        const scalar_t* __restrict__ v,
                                        const float* __restrict__ lse,
                                        int64_t T, int64_t H_q, int64_t H_kv,
                                        int64_t D, int64_t prefix_len,
                                        int64_t window_size) {
    int64_t t = blockIdx.x;
    int64_t bh = blockIdx.y;
    int64_t b = bh / H_q;
    int64_t h_q = bh % H_q;
    int64_t h_kv = h_q / (H_q / H_kv);
    int lane = threadIdx.x;

    float scale = rsqrtf(static_cast<float>(D));
    int64_t q_off = ((b * T + t) * H_q + h_q) * D;
    const scalar_t* q_ptr = q + q_off;
    const scalar_t* do_ptr = dout + q_off;
    const scalar_t* o_ptr = out + q_off;

    float q_reg[kMaxElemsPerLane], do_reg[kMaxElemsPerLane], dq_acc[kMaxElemsPerLane];
    float delta_part = 0.0f;
    int elems = 0;
    for (int64_t d = lane; d < D; d += 32) {
        q_reg[elems] = to_f32(q_ptr[d]);
        do_reg[elems] = to_f32(do_ptr[d]);
        dq_acc[elems] = 0.0f;
        delta_part += do_reg[elems] * to_f32(o_ptr[d]);
        ++elems;
    }

    float delta = warp_reduce_sum(delta_part);
    if (lane == 0) delta_buf[bh * T + t] = delta;

    float lse_t = lse[bh * T + t];
    int64_t min_j = 0, max_j = 0;
    get_kv_bounds(t, T, prefix_len, window_size, min_j, max_j);

    for (int64_t j = min_j; j <= max_j; ++j) {
        const scalar_t* k_ptr = k + ((b * T + j) * H_kv + h_kv) * D;
        const scalar_t* v_ptr = v + ((b * T + j) * H_kv + h_kv) * D;

        float qk = 0.0f, dp = 0.0f;
        for (int e = 0; e < elems; ++e) {
            int64_t d = lane + e * 32;
            qk += q_reg[e] * to_f32(k_ptr[d]);
            dp += do_reg[e] * to_f32(v_ptr[d]);
        }
        float score = warp_reduce_sum(qk) * scale;
        float p = expf(score - lse_t);
        float ds = p * (warp_reduce_sum(dp) - delta) * scale;
        for (int e = 0; e < elems; ++e) dq_acc[e] += ds * to_f32(k_ptr[lane + e * 32]);
    }

    scalar_t* dq_ptr = dq + q_off;
    for (int e = 0; e < elems; ++e) dq_ptr[lane + e * 32] = from_f32<scalar_t>(dq_acc[e]);
}

__global__ void attention_bwd_dkv_kernel(scalar_t* __restrict__ dk,
                                         scalar_t* __restrict__ dv,
                                         const scalar_t* __restrict__ dout,
                                         const scalar_t* __restrict__ q,
                                         const scalar_t* __restrict__ k,
                                         const scalar_t* __restrict__ v,
                                         const float* __restrict__ lse,
                                         const float* __restrict__ delta_buf,
                                         int64_t T, int64_t H_q, int64_t H_kv,
                                         int64_t D, int64_t prefix_len,
                                         int64_t window_size) {
    int64_t j = blockIdx.x;
    int64_t bh_kv = blockIdx.y;
    int64_t b = bh_kv / H_kv;
    int64_t h_kv = bh_kv % H_kv;
    int64_t group_size = H_q / H_kv;
    int lane = threadIdx.x;

    float scale = rsqrtf(static_cast<float>(D));
    int64_t kv_off = ((b * T + j) * H_kv + h_kv) * D;
    const scalar_t* k_ptr = k + kv_off;
    const scalar_t* v_ptr = v + kv_off;

    float k_reg[kMaxElemsPerLane], v_reg[kMaxElemsPerLane];
    float dk_acc[kMaxElemsPerLane], dv_acc[kMaxElemsPerLane];
    int elems = 0;
    for (int64_t d = lane; d < D; d += 32) {
        k_reg[elems] = to_f32(k_ptr[d]);
        v_reg[elems] = to_f32(v_ptr[d]);
        dk_acc[elems] = 0.0f;
        dv_acc[elems] = 0.0f;
        ++elems;
    }

    int64_t min_t = (j < prefix_len) ? 0 : j;
    int64_t max_t = T - 1;
    if (window_size > 0) {
        int64_t w_end = j + window_size - 1;
        if (j < prefix_len && (prefix_len - 1) > w_end) w_end = prefix_len - 1;
        if (w_end < max_t) max_t = w_end;
    }

    for (int64_t g = 0; g < group_size; ++g) {
        int64_t h_q = h_kv * group_size + g;
        int64_t bh = b * H_q + h_q;

        for (int64_t t = min_t; t <= max_t; ++t) {
            int64_t q_off = ((b * T + t) * H_q + h_q) * D;
            const scalar_t* q_ptr = q + q_off;
            const scalar_t* do_ptr = dout + q_off;

            float qk = 0.0f, dp = 0.0f;
            for (int e = 0; e < elems; ++e) {
                int64_t d = lane + e * 32;
                qk += to_f32(q_ptr[d]) * k_reg[e];
                dp += to_f32(do_ptr[d]) * v_reg[e];
            }
            float score = warp_reduce_sum(qk) * scale;
            float p = expf(score - lse[bh * T + t]);
            float ds = p * (warp_reduce_sum(dp) - delta_buf[bh * T + t]) * scale;

            for (int e = 0; e < elems; ++e) {
                int64_t d = lane + e * 32;
                dv_acc[e] += p * to_f32(do_ptr[d]);
                dk_acc[e] += ds * to_f32(q_ptr[d]);
            }
        }
    }

    scalar_t* dk_ptr = dk + kv_off;
    scalar_t* dv_ptr = dv + kv_off;
    for (int e = 0; e < elems; ++e) {
        int64_t d = lane + e * 32;
        dk_ptr[d] = from_f32<scalar_t>(dk_acc[e]);
        dv_ptr[d] = from_f32<scalar_t>(dv_acc[e]);
    }
}

} // namespace

void attention_forward(scalar_t* out, float* lse, const scalar_t* q,
                       const scalar_t* k, const scalar_t* v, int64_t B, int64_t T,
                       int64_t H_q, int64_t H_kv, int64_t D, int64_t prefix_len,
                       int64_t window_size, cudaStream_t stream) {
    dim3 grid(static_cast<unsigned int>(T), static_cast<unsigned int>(B * H_q));
    attention_forward_kernel<<<grid, 32, 0, stream>>>(
        out, lse, q, k, v, T, H_q, H_kv, D, prefix_len, window_size);
    CUDA_CHECK(cudaGetLastError());
}

void attention_backward(scalar_t* dq, scalar_t* dk, scalar_t* dv, float* delta_buf,
                        const scalar_t* dout, const scalar_t* out, const scalar_t* q,
                        const scalar_t* k, const scalar_t* v, const float* lse,
                        int64_t B, int64_t T, int64_t H_q, int64_t H_kv, int64_t D,
                        int64_t prefix_len, int64_t window_size,
                        cudaStream_t stream) {
    dim3 grid_q(static_cast<unsigned int>(T), static_cast<unsigned int>(B * H_q));
    attention_bwd_dq_kernel<<<grid_q, 32, 0, stream>>>(
        dq, delta_buf, dout, out, q, k, v, lse, T, H_q, H_kv, D, prefix_len, window_size);
    CUDA_CHECK(cudaGetLastError());

    dim3 grid_kv(static_cast<unsigned int>(T), static_cast<unsigned int>(B * H_kv));
    attention_bwd_dkv_kernel<<<grid_kv, 32, 0, stream>>>(
        dk, dv, dout, q, k, v, lse, delta_buf, T, H_q, H_kv, D, prefix_len, window_size);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace aphelion