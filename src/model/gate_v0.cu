#include "aphelion/model_v0.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace aphelion {
namespace {

__global__ void embed_lookup_kernel(scalar_t* __restrict__ out,
                                    const float* __restrict__ tok_emb,
                                    const int32_t* __restrict__ tokens,
                                    int64_t total_rows, int64_t D) {
    int64_t row = blockIdx.x;
    if (row >= total_rows) return;
    int32_t tok = tokens[row];
    const float* emb_row = tok_emb + static_cast<int64_t>(tok) * D;
    scalar_t* out_row = out + row * D;
    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
        out_row[d] = emb_row[d];
    }
}

__global__ void embed_scatter_grad_kernel(float* __restrict__ d_tok_emb,
                                          const scalar_t* __restrict__ d_x,
                                          const int32_t* __restrict__ tokens,
                                          int64_t total_rows, int64_t D) {
    int64_t row = blockIdx.x;
    if (row >= total_rows) return;
    int32_t tok = tokens[row];
    float* emb_grad = d_tok_emb + static_cast<int64_t>(tok) * D;
    const scalar_t* dx_row = d_x + row * D;
    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) {
        atomicAdd(&emb_grad[d], dx_row[d]);
    }
}

__global__ void accum_f32_from_scalar_kernel(float* __restrict__ dst,
                                             const scalar_t* __restrict__ src,
                                             int64_t numel) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) {
        dst[i] += static_cast<float>(src[i]);
    }
}

__global__ void add_residual_kernel(scalar_t* __restrict__ dst,
                                    const scalar_t* __restrict__ a,
                                    const scalar_t* __restrict__ b,
                                    int64_t numel) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) dst[i] = a[i] + b[i];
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
    u1 = fmaxf(u1, 1e-7f);
    float z0 = sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
    dst[i] = z0 * std;
}

__global__ void fill_const_kernel(float* __restrict__ dst, int64_t numel, float val) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) dst[i] = val;
}

void launch_init_normal(float* ptr, int64_t n, float std, uint64_t seed) {
    unsigned int g = static_cast<unsigned int>((n + 255) / 256);
    init_normal_kernel<<<g, 256>>>(ptr, n, std, seed);
    CUDA_CHECK(cudaGetLastError());
}

void launch_fill(float* ptr, int64_t n, float val) {
    unsigned int g = static_cast<unsigned int>((n + 255) / 256);
    fill_const_kernel<<<g, 256>>>(ptr, n, val);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

size_t V0Weights::total_floats(const V0Config& cfg) const {
    int64_t L = cfg.n_layers, D = cfg.d_model, D_ff = cfg.d_ff;
    int64_t q_dim = cfg.n_q_heads * cfg.d_head;
    int64_t kv_dim = cfg.n_kv_heads * cfg.d_head;
    int64_t total = cfg.vocab_size * D + D +
                    L * (2 * D + q_dim * D + 2 * kv_dim * D + D * q_dim +
                         2 * cfg.d_head + 2 * D_ff * D + D * D_ff);
    return static_cast<size_t>(total);
}

void V0Grads::zero(const V0Config& cfg, cudaStream_t stream) {
    int64_t L = cfg.n_layers, D = cfg.d_model, D_ff = cfg.d_ff;
    int64_t q_dim = cfg.n_q_heads * cfg.d_head;
    int64_t kv_dim = cfg.n_kv_heads * cfg.d_head;

    CUDA_CHECK(cudaMemsetAsync(tok_emb, 0, cfg.vocab_size * D * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(final_norm, 0, D * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(attn_norm, 0, L * D * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(wq, 0, L * q_dim * D * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(wk, 0, L * kv_dim * D * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(wv, 0, L * kv_dim * D * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(wo, 0, L * D * q_dim * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(q_norm, 0, L * cfg.d_head * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(k_norm, 0, L * cfg.d_head * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(ffn_norm, 0, L * D * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(w_gate, 0, L * D_ff * D * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(w_up, 0, L * D_ff * D * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(w_down, 0, L * D * D_ff * sizeof(float), stream));
}

void v0_init_weights_and_grads(GpuArena& arena, const V0Config& cfg,
                               V0Weights& w, V0Grads& g) {
    static_assert(!kUseBf16, "Gate 0 V0 runs in FP32 on T4");
    int64_t L = cfg.n_layers, D = cfg.d_model, D_ff = cfg.d_ff;
    int64_t q_dim = cfg.n_q_heads * cfg.d_head;
    int64_t kv_dim = cfg.n_kv_heads * cfg.d_head;
    int64_t vd = cfg.vocab_size * D;

    float base_std = 0.02f;
    float res_std = 0.02f / std::sqrt(2.0f * static_cast<float>(L));

    w.tok_emb = arena.alloc<float>({cfg.vocab_size, D}).data;
    w.final_norm = arena.alloc<float>({D}).data;
    w.attn_norm = arena.alloc<float>({L, D}).data;
    w.wq = arena.alloc<float>({L, q_dim, D}).data;
    w.wk = arena.alloc<float>({L, kv_dim, D}).data;
    w.wv = arena.alloc<float>({L, kv_dim, D}).data;
    w.wo = arena.alloc<float>({L, D, q_dim}).data;
    w.q_norm = arena.alloc<float>({L, cfg.d_head}).data;
    w.k_norm = arena.alloc<float>({L, cfg.d_head}).data;
    w.ffn_norm = arena.alloc<float>({L, D}).data;
    w.w_gate = arena.alloc<float>({L, D_ff, D}).data;
    w.w_up = arena.alloc<float>({L, D_ff, D}).data;
    w.w_down = arena.alloc<float>({L, D, D_ff}).data;

    g.tok_emb = arena.alloc<float>({cfg.vocab_size, D}).data;
    g.final_norm = arena.alloc<float>({D}).data;
    g.attn_norm = arena.alloc<float>({L, D}).data;
    g.wq = arena.alloc<float>({L, q_dim, D}).data;
    g.wk = arena.alloc<float>({L, kv_dim, D}).data;
    g.wv = arena.alloc<float>({L, kv_dim, D}).data;
    g.wo = arena.alloc<float>({L, D, q_dim}).data;
    g.q_norm = arena.alloc<float>({L, cfg.d_head}).data;
    g.k_norm = arena.alloc<float>({L, cfg.d_head}).data;
    g.ffn_norm = arena.alloc<float>({L, D}).data;
    g.w_gate = arena.alloc<float>({L, D_ff, D}).data;
    g.w_up = arena.alloc<float>({L, D_ff, D}).data;
    g.w_down = arena.alloc<float>({L, D, D_ff}).data;

    launch_init_normal(w.tok_emb, vd, base_std, 101);
    launch_fill(w.final_norm, D, 1.0f);
    launch_fill(w.attn_norm, L * D, 1.0f);
    launch_init_normal(w.wq, L * q_dim * D, base_std, 102);
    launch_init_normal(w.wk, L * kv_dim * D, base_std, 103);
    launch_init_normal(w.wv, L * kv_dim * D, base_std, 104);
    launch_init_normal(w.wo, L * D * q_dim, res_std, 105);
    launch_fill(w.q_norm, L * cfg.d_head, 1.0f);
    launch_fill(w.k_norm, L * cfg.d_head, 1.0f);
    launch_fill(w.ffn_norm, L * D, 1.0f);
    launch_init_normal(w.w_gate, L * D_ff * D, base_std, 106);
    launch_init_normal(w.w_up, L * D_ff * D, base_std, 107);
    launch_init_normal(w.w_down, L * D * D_ff, res_std, 108);
}

void v0_alloc_scratch(GpuArena& arena, const V0Config& cfg, int64_t B, int64_t T,
                      int64_t chunk_rows, V0Scratch& s) {
    int64_t L = cfg.n_layers, D = cfg.d_model, D_ff = cfg.d_ff;
    int64_t q_dim = cfg.n_q_heads * cfg.d_head;
    int64_t kv_dim = cfg.n_kv_heads * cfg.d_head;
    int64_t bt = B * T;

    s.x_cur = arena.alloc<float>({B, T, D}).data;
    s.x_next = arena.alloc<float>({B, T, D}).data;
    s.norm_out = arena.alloc<float>({B, T, D}).data;
    s.rstd_ln = arena.alloc<float>({L * 2 * bt}).data;
    s.q_raw = arena.alloc<float>({B, T, q_dim}).data;
    s.k_raw = arena.alloc<float>({B, T, kv_dim}).data;
    s.v_raw = arena.alloc<float>({B, T, kv_dim}).data;
    s.q_rot = arena.alloc<float>({B, T, q_dim}).data;
    s.k_rot = arena.alloc<float>({B, T, kv_dim}).data;
    s.rstd_q = arena.alloc<float>({L * bt * cfg.n_q_heads}).data;
    s.rstd_k = arena.alloc<float>({L * bt * cfg.n_kv_heads}).data;
    s.attn_out = arena.alloc<float>({B, T, q_dim}).data;
    s.lse = arena.alloc<float>({L * B * cfg.n_q_heads * T}).data;
    s.proj_out = arena.alloc<float>({B, T, D}).data;
    s.gate = arena.alloc<float>({B, T, D_ff}).data;
    s.up = arena.alloc<float>({B, T, D_ff}).data;
    s.swiglu_out = arena.alloc<float>({B, T, D_ff}).data;

    s.saved_attn_in = arena.alloc<float>({L, bt, D}).data;
    s.saved_q_rot = arena.alloc<float>({L, bt, q_dim}).data;
    s.saved_k_rot = arena.alloc<float>({L, bt, kv_dim}).data;
    s.saved_v = arena.alloc<float>({L, bt, kv_dim}).data;
    s.saved_attn_out = arena.alloc<float>({L, bt, q_dim}).data;
    s.saved_ffn_in = arena.alloc<float>({L, bt, D}).data;
    s.saved_gate = arena.alloc<float>({L, bt, D_ff}).data;
    s.saved_up = arena.alloc<float>({L, bt, D_ff}).data;

    s.d_x = arena.alloc<float>({B, T, D}).data;
    s.d_norm = arena.alloc<float>({B, T, D}).data;
    s.d_q = arena.alloc<float>({B, T, q_dim}).data;
    s.d_k = arena.alloc<float>({B, T, kv_dim}).data;
    s.d_v = arena.alloc<float>({B, T, kv_dim}).data;
    s.dq_rot = arena.alloc<float>({B, T, q_dim}).data;
    s.dk_rot = arena.alloc<float>({B, T, kv_dim}).data;
    s.d_attn_out = arena.alloc<float>({B, T, q_dim}).data;
    s.d_gate = arena.alloc<float>({B, T, D_ff}).data;
    s.d_up = arena.alloc<float>({B, T, D_ff}).data;
    s.d_swiglu = arena.alloc<float>({B, T, D_ff}).data;
    s.delta_buf = arena.alloc<float>({B * cfg.n_q_heads * T}).data;
    s.ce_logits = arena.alloc<float>({chunk_rows * cfg.vocab_size}).data;
    s.d_w_emb_tmp = arena.alloc<float>({cfg.vocab_size * D}).data;
    s.d_w_emb_acc = arena.alloc<float>({cfg.vocab_size * D}).data;
    s.loss_val = arena.alloc<float>({1}).data;
}

void v0_forward_backward(const BlasContext& blas, const V0Config& cfg,
                       const V0Weights& w, V0Grads& g, V0Scratch& s,
                       const int32_t* input_tokens, const int32_t* target_tokens,
                       int64_t B, int64_t T, int64_t chunk_rows,
                       float* host_loss, cudaStream_t stream) {
    int64_t L = cfg.n_layers, D = cfg.d_model, D_ff = cfg.d_ff;
    int64_t H_q = cfg.n_q_heads, H_kv = cfg.n_kv_heads, D_h = cfg.d_head;
    int64_t q_dim = H_q * D_h, kv_dim = H_kv * D_h;
    int64_t bt = B * T;
    int64_t vd = cfg.vocab_size * D;

    g.zero(cfg, stream);

    embed_lookup_kernel<<<static_cast<unsigned int>(bt), 256, 0, stream>>>(
        s.x_cur, w.tok_emb, input_tokens, bt, D);
    CUDA_CHECK(cudaGetLastError());

    for (int64_t l = 0; l < L; ++l) {
        scalar_t* layer_attn_in = s.saved_attn_in + l * bt * D;
        CUDA_CHECK(cudaMemcpyAsync(layer_attn_in, s.x_cur, bt * D * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));

        float* rstd_a = s.rstd_ln + (2 * l) * bt;
        rmsnorm_forward(s.norm_out, rstd_a, s.x_cur, w.attn_norm + l * D, bt, D, cfg.rms_eps, stream);

        gemm_forward(blas, s.q_raw, s.norm_out, w.wq + l * q_dim * D, bt, q_dim, D, stream);
        gemm_forward(blas, s.k_raw, s.norm_out, w.wk + l * kv_dim * D, bt, kv_dim, D, stream);
        gemm_forward(blas, s.v_raw, s.norm_out, w.wv + l * kv_dim * D, bt, kv_dim, D, stream);

        scalar_t* sq = s.saved_q_rot + l * bt * q_dim;
        scalar_t* sk = s.saved_k_rot + l * bt * kv_dim;
        scalar_t* sv = s.saved_v + l * bt * kv_dim;

        rope_qknorm_forward(sq, s.rstd_q + l * bt * H_q, s.q_raw, w.q_norm + l * D_h,
                            B, T, H_q, D_h, cfg.rms_eps, cfg.rope_theta, stream);
        rope_qknorm_forward(sk, s.rstd_k + l * bt * H_kv, s.k_raw, w.k_norm + l * D_h,
                            B, T, H_kv, D_h, cfg.rms_eps, cfg.rope_theta, stream);
        CUDA_CHECK(cudaMemcpyAsync(sv, s.v_raw, bt * kv_dim * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));

        scalar_t* sa_out = s.saved_attn_out + l * bt * q_dim;
        attention_forward(sa_out, s.lse + l * B * H_q * T, sq, sk, sv,
                          B, T, H_q, H_kv, D_h, cfg.prefix_len, stream);
        gemm_forward(blas, s.proj_out, sa_out, w.wo + l * D * q_dim, bt, D, q_dim, stream);

        unsigned int g_res = static_cast<unsigned int>((bt * D + 255) / 256);
        add_residual_kernel<<<g_res, 256, 0, stream>>>(s.x_next, s.x_cur, s.proj_out, bt * D);
        CUDA_CHECK(cudaGetLastError());

        scalar_t* layer_ffn_in = s.saved_ffn_in + l * bt * D;
        CUDA_CHECK(cudaMemcpyAsync(layer_ffn_in, s.x_next, bt * D * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));

        float* rstd_f = s.rstd_ln + (2 * l + 1) * bt;
        rmsnorm_forward(s.norm_out, rstd_f, s.x_next, w.ffn_norm + l * D, bt, D, cfg.rms_eps, stream);

        scalar_t* sg = s.saved_gate + l * bt * D_ff;
        scalar_t* su = s.saved_up + l * bt * D_ff;
        gemm_forward(blas, sg, s.norm_out, w.w_gate + l * D_ff * D, bt, D_ff, D, stream);
        gemm_forward(blas, su, s.norm_out, w.w_up + l * D_ff * D, bt, D_ff, D, stream);
        swiglu_forward(s.swiglu_out, sg, su, bt * D_ff, stream);
        gemm_forward(blas, s.proj_out, s.swiglu_out, w.w_down + l * D * D_ff, bt, D, D_ff, stream);

        add_residual_kernel<<<g_res, 256, 0, stream>>>(s.x_cur, s.x_next, s.proj_out, bt * D);
        CUDA_CHECK(cudaGetLastError());
    }

    float* rstd_final = s.rstd_ln;
    rmsnorm_forward(s.norm_out, rstd_final, s.x_cur, w.final_norm, bt, D, cfg.rms_eps, stream);

    chunked_ce_forward_backward(blas, s.loss_val, s.d_norm, s.d_w_emb_acc, s.ce_logits,
                                s.d_w_emb_tmp, s.norm_out, w.tok_emb, target_tokens,
                                bt, D, cfg.vocab_size, chunk_rows, stream);

    unsigned int g_vd = static_cast<unsigned int>((vd + 255) / 256);
    accum_f32_from_scalar_kernel<<<g_vd, 256, 0, stream>>>(g.tok_emb, s.d_w_emb_acc, vd);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpyAsync(host_loss, s.loss_val, sizeof(float),
                               cudaMemcpyDeviceToHost, stream));

    rmsnorm_backward(s.d_x, g.final_norm, s.d_norm, s.x_cur, w.final_norm, rstd_final,
                     bt, D, stream);

    for (int64_t l = L - 1; l >= 0; --l) {
        scalar_t* layer_ffn_in = s.saved_ffn_in + l * bt * D;
        scalar_t* sg = s.saved_gate + l * bt * D_ff;
        scalar_t* su = s.saved_up + l * bt * D_ff;
        float* rstd_f = s.rstd_ln + (2 * l + 1) * bt;

        CUDA_CHECK(cudaMemcpyAsync(s.x_next, s.d_x, bt * D * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
        swiglu_forward(s.swiglu_out, sg, su, bt * D_ff, stream);
        gemm_backward(blas, s.d_swiglu, g.w_down + l * D * D_ff, s.d_x, s.swiglu_out,
                      w.w_down + l * D * D_ff, bt, D, D_ff, false, stream);
        swiglu_backward(s.d_gate, s.d_up, s.d_swiglu, sg, su, bt * D_ff, stream);

        rmsnorm_forward(s.norm_out, rstd_f, layer_ffn_in, w.ffn_norm + l * D, bt, D, cfg.rms_eps, stream);
        gemm_backward(blas, s.d_norm, g.w_gate + l * D_ff * D, s.d_gate, s.norm_out,
                      w.w_gate + l * D_ff * D, bt, D_ff, D, false, stream);
        gemm_backward(blas, s.proj_out, g.w_up + l * D_ff * D, s.d_up, s.norm_out,
                      w.w_up + l * D_ff * D, bt, D_ff, D, false, stream);

        unsigned int g_res = static_cast<unsigned int>((bt * D + 255) / 256);
        add_residual_kernel<<<g_res, 256, 0, stream>>>(s.d_norm, s.d_norm, s.proj_out, bt * D);
        CUDA_CHECK(cudaGetLastError());

        rmsnorm_backward(s.d_x, g.ffn_norm + l * D, s.d_norm, layer_ffn_in,
                         w.ffn_norm + l * D, rstd_f, bt, D, stream);
        add_residual_kernel<<<g_res, 256, 0, stream>>>(s.d_x, s.d_x, s.x_next, bt * D);
        CUDA_CHECK(cudaGetLastError());

        scalar_t* layer_attn_in = s.saved_attn_in + l * bt * D;
        scalar_t* sq = s.saved_q_rot + l * bt * q_dim;
        scalar_t* sk = s.saved_k_rot + l * bt * kv_dim;
        scalar_t* sv = s.saved_v + l * bt * kv_dim;
        scalar_t* sa_out = s.saved_attn_out + l * bt * q_dim;
        float* rstd_a = s.rstd_ln + (2 * l) * bt;

        CUDA_CHECK(cudaMemcpyAsync(s.x_next, s.d_x, bt * D * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
        gemm_backward(blas, s.d_attn_out, g.wo + l * D * q_dim, s.d_x, sa_out,
                      w.wo + l * D * q_dim, bt, D, q_dim, false, stream);
        attention_backward(s.d_q, s.d_k, s.d_v, s.delta_buf, s.d_attn_out, sa_out,
                           sq, sk, sv, s.lse + l * B * H_q * T,
                           B, T, H_q, H_kv, D_h, cfg.prefix_len, stream);

        rmsnorm_forward(s.norm_out, rstd_a, layer_attn_in, w.attn_norm + l * D, bt, D, cfg.rms_eps, stream);
        gemm_forward(blas, s.q_raw, s.norm_out, w.wq + l * q_dim * D, bt, q_dim, D, stream);
        gemm_forward(blas, s.k_raw, s.norm_out, w.wk + l * kv_dim * D, bt, kv_dim, D, stream);

        rope_qknorm_backward(s.dq_rot, g.q_norm + l * D_h, s.d_q, s.q_raw,
                             w.q_norm + l * D_h, s.rstd_q + l * bt * H_q,
                             B, T, H_q, D_h, cfg.rope_theta, stream);
        rope_qknorm_backward(s.dk_rot, g.k_norm + l * D_h, s.d_k, s.k_raw,
                             w.k_norm + l * D_h, s.rstd_k + l * bt * H_kv,
                             B, T, H_kv, D_h, cfg.rope_theta, stream);

        gemm_backward(blas, s.d_norm, g.wq + l * q_dim * D, s.dq_rot, s.norm_out,
                      w.wq + l * q_dim * D, bt, q_dim, D, false, stream);
        gemm_backward(blas, s.proj_out, g.wk + l * kv_dim * D, s.dk_rot, s.norm_out,
                      w.wk + l * kv_dim * D, bt, kv_dim, D, false, stream);
        add_residual_kernel<<<g_res, 256, 0, stream>>>(s.d_norm, s.d_norm, s.proj_out, bt * D);
        CUDA_CHECK(cudaGetLastError());

        gemm_backward(blas, s.swiglu_out, g.wv + l * kv_dim * D, s.d_v, s.norm_out,
                      w.wv + l * kv_dim * D, bt, kv_dim, D, false, stream);
        add_residual_kernel<<<g_res, 256, 0, stream>>>(s.d_norm, s.d_norm, s.swiglu_out, bt * D);
        CUDA_CHECK(cudaGetLastError());

        rmsnorm_backward(s.d_x, g.attn_norm + l * D, s.d_norm, layer_attn_in,
                         w.attn_norm + l * D, rstd_a, bt, D, stream);
        add_residual_kernel<<<g_res, 256, 0, stream>>>(s.d_x, s.d_x, s.x_next, bt * D);
        CUDA_CHECK(cudaGetLastError());
    }

    embed_scatter_grad_kernel<<<static_cast<unsigned int>(bt), 256, 0, stream>>>(
        g.tok_emb, s.d_x, input_tokens, bt, D);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace aphelion