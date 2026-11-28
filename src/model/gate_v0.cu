#include "aphelion/model_v0.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace aphelion {
namespace {

__global__ void embed_lookup_kernel(scalar_t* __restrict__ out,
                                    const scalar_t* __restrict__ tok_emb,
                                    const int32_t* __restrict__ tokens,
                                    int64_t total_rows, int64_t D) {
    int64_t row = blockIdx.x;
    if (row >= total_rows) return;
    const scalar_t* emb_row = tok_emb + static_cast<int64_t>(tokens[row]) * D;
    scalar_t* out_row = out + row * D;
    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) out_row[d] = from_f32<scalar_t>(to_f32(emb_row[d]));
}

__global__ void embed_scatter_grad_kernel(float* __restrict__ d_tok_emb,
                                          const scalar_t* __restrict__ d_x,
                                          const int32_t* __restrict__ tokens,
                                          int64_t total_rows, int64_t D) {
    int64_t row = blockIdx.x;
    if (row >= total_rows) return;
    float* emb_grad = d_tok_emb + static_cast<int64_t>(tokens[row]) * D;
    const scalar_t* dx_row = d_x + row * D;
    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) atomicAdd(&emb_grad[d], to_f32(dx_row[d]));
}

__global__ void accum_f32_kernel(float* __restrict__ dst,
                                 const float* __restrict__ src,
                                 int64_t numel) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) dst[i] += src[i];
}

__global__ void add_residual_kernel(scalar_t* __restrict__ dst,
                                    const scalar_t* __restrict__ a,
                                    const scalar_t* __restrict__ b,
                                    int64_t numel) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < numel) dst[i] = from_f32<scalar_t>(to_f32(a[i]) + to_f32(b[i]));
}

__global__ void gather_positions_kernel(scalar_t* __restrict__ out,
                                        const scalar_t* __restrict__ src,
                                        const int32_t* __restrict__ pos,
                                        int64_t B, int64_t K, int64_t T, int64_t D) {
    int64_t bk = blockIdx.x;
    if (bk >= B * K) return;
    int64_t b = bk / K;
    int64_t t = pos[bk];
    const scalar_t* s_row = src + (b * T + t) * D;
    scalar_t* o_row = out + bk * D;
    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) o_row[d] = s_row[d];
}

__device__ __forceinline__ void atomic_add_scalar(float* dst, float val) {
    atomicAdd(dst, val);
}

#ifdef APHELION_BF16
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
        __nv_bfloat16 nxt = __float2bfloat16(__bfloat162float(cur) + __bfloat162float(val));
        unsigned short nxt_raw = *reinterpret_cast<unsigned short*>(&nxt);
        unsigned int new_w = hi ? ((assumed & 0x0000ffffu) | (static_cast<unsigned int>(nxt_raw) << 16))
                                : ((assumed & 0xffff0000u) | static_cast<unsigned int>(nxt_raw));
        old_w = atomicCAS(base, assumed, new_w);
    } while (assumed != old_w);
#endif
}
#endif

__global__ void scatter_add_positions_kernel(scalar_t* __restrict__ dst,
                                             const scalar_t* __restrict__ grad,
                                             const int32_t* __restrict__ pos,
                                             int64_t B, int64_t K, int64_t T, int64_t D) {
    int64_t bk = blockIdx.x;
    if (bk >= B * K) return;
    int64_t b = bk / K;
    int64_t t = pos[bk];
    scalar_t* d_row = dst + (b * T + t) * D;
    const scalar_t* g_row = grad + bk * D;
    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) atomic_add_scalar(&d_row[d], g_row[d]);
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

void launch_init_normal(float* ptr, int64_t n, float std, uint64_t seed) {
    init_normal_kernel<<<static_cast<unsigned int>((n + 255) / 256), 256>>>(ptr, n, std, seed);
    CUDA_CHECK(cudaGetLastError());
}

void launch_fill(float* ptr, int64_t n, float val) {
    fill_const_kernel<<<static_cast<unsigned int>((n + 255) / 256), 256>>>(ptr, n, val);
    CUDA_CHECK(cudaGetLastError());
}

// Template because a discarded `if constexpr` branch is still type-checked, and
// float* does not convert to the bf16 overload's src type.
template <typename T>
void stage_logits_f32(float* dst, const T* src, int64_t numel, cudaStream_t stream) {
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        cast_bf16_to_f32(dst, src, numel, stream);
    } else {
        CUDA_CHECK(cudaMemcpyAsync(dst, src, static_cast<size_t>(numel) * sizeof(T),
                                   cudaMemcpyDeviceToDevice, stream));
    }
}

void run_single_layer_forward(const BlasContext& blas, const V0Config& cfg,
                              const V0Weights& w, V0Scratch& s,
                              const scalar_t* layer_in, scalar_t* layer_out,
                              int64_t l, int64_t B, int64_t T, cudaStream_t stream) {
    int64_t D = cfg.d_model, D_ff = cfg.d_ff;
    int64_t H_q = cfg.n_q_heads, H_kv = cfg.n_kv_heads, D_h = cfg.d_head;
    int64_t q_dim = H_q * D_h, kv_dim = H_kv * D_h, bt = B * T;
    int64_t win = (cfg.swa_period > 0 && (l + 1) % cfg.swa_period == 0) ? 0 : cfg.swa_window;
    unsigned int g_res = static_cast<unsigned int>((bt * D + 255) / 256);

    rmsnorm_forward(s.norm_out, s.rstd_ln, layer_in, w.cw.attn_norm + l * D, bt, D, cfg.rms_eps, stream);
    gemm_forward(blas, s.q_raw, s.norm_out, w.cw.wq + l * q_dim * D, bt, q_dim, D, stream);
    gemm_forward(blas, s.k_raw, s.norm_out, w.cw.wk + l * kv_dim * D, bt, kv_dim, D, stream);
    gemm_forward(blas, s.v_raw, s.norm_out, w.cw.wv + l * kv_dim * D, bt, kv_dim, D, stream);

    rope_qknorm_forward(s.q_rot, s.rstd_q, s.q_raw, w.cw.q_norm + l * D_h, B, T, H_q, D_h, cfg.rms_eps, cfg.rope_theta, stream);
    rope_qknorm_forward(s.k_rot, s.rstd_k, s.k_raw, w.cw.k_norm + l * D_h, B, T, H_kv, D_h, cfg.rms_eps, cfg.rope_theta, stream);

    attention_forward(s.attn_out, s.lse, s.q_rot, s.k_rot, s.v_raw, B, T, H_q, H_kv, D_h, cfg.prefix_len, win, stream);
    gemm_forward(blas, s.proj_out, s.attn_out, w.cw.wo + l * D * q_dim, bt, D, q_dim, stream);
    add_residual_kernel<<<g_res, 256, 0, stream>>>(s.saved_ffn_in, layer_in, s.proj_out, bt * D);
    CUDA_CHECK(cudaGetLastError());

    rmsnorm_forward(s.norm_out, s.rstd_ln + bt, s.saved_ffn_in, w.cw.ffn_norm + l * D, bt, D, cfg.rms_eps, stream);
    gemm_forward(blas, s.gate, s.norm_out, w.cw.w_gate + l * D_ff * D, bt, D_ff, D, stream);
    gemm_forward(blas, s.up, s.norm_out, w.cw.w_up + l * D_ff * D, bt, D_ff, D, stream);
    swiglu_forward(s.swiglu_out, s.gate, s.up, bt * D_ff, stream);
    gemm_forward(blas, s.proj_out, s.swiglu_out, w.cw.w_down + l * D * D_ff, bt, D, D_ff, stream);
    add_residual_kernel<<<g_res, 256, 0, stream>>>(layer_out, s.saved_ffn_in, s.proj_out, bt * D);
    CUDA_CHECK(cudaGetLastError());
}

void run_forward_layers(const BlasContext& blas, const V0Config& cfg,
                        const V0Weights& w, V0Scratch& s,
                        const int32_t* input_tokens, int64_t B, int64_t T,
                        bool save_checkpoints, cudaStream_t stream) {
    int64_t L = cfg.n_layers, D = cfg.d_model, bt = B * T;
    embed_lookup_kernel<<<static_cast<unsigned int>(bt), 256, 0, stream>>>(s.x_cur, w.cw.tok_emb, input_tokens, bt, D);
    CUDA_CHECK(cudaGetLastError());

    for (int64_t l = 0; l < L; ++l) {
        if (save_checkpoints) {
            CUDA_CHECK(cudaMemcpyAsync(s.saved_attn_in + l * bt * D, s.x_cur,
                                       bt * D * sizeof(scalar_t), cudaMemcpyDeviceToDevice, stream));
        }
        run_single_layer_forward(blas, cfg, w, s, s.x_cur, s.x_cur, l, B, T, stream);
    }
}

void run_backward_layers(const BlasContext& blas, const V0Config& cfg,
                         const V0Weights& w, V0Grads& g, V0Scratch& s,
                         const int32_t* input_tokens, int64_t B, int64_t T,
                         bool accum_grads, cudaStream_t stream) {
    int64_t L = cfg.n_layers, D = cfg.d_model, D_ff = cfg.d_ff;
    int64_t H_q = cfg.n_q_heads, H_kv = cfg.n_kv_heads, D_h = cfg.d_head;
    int64_t q_dim = H_q * D_h, kv_dim = H_kv * D_h, bt = B * T;
    unsigned int g_res = static_cast<unsigned int>((bt * D + 255) / 256);

    for (int64_t l = L - 1; l >= 0; --l) {
        int64_t win = (cfg.swa_period > 0 && (l + 1) % cfg.swa_period == 0) ? 0 : cfg.swa_window;
        const scalar_t* layer_attn_in = s.saved_attn_in + l * bt * D;

        run_single_layer_forward(blas, cfg, w, s, layer_attn_in, s.x_cur, l, B, T, stream);

        CUDA_CHECK(cudaMemcpyAsync(s.x_next, s.d_x, bt * D * sizeof(scalar_t), cudaMemcpyDeviceToDevice, stream));
        gemm_backward(blas, s.d_swiglu, g.w_down + l * D * D_ff, s.d_x, s.swiglu_out, w.cw.w_down + l * D * D_ff, bt, D, D_ff, accum_grads, stream);
        swiglu_backward(s.d_gate, s.d_up, s.d_swiglu, s.gate, s.up, bt * D_ff, stream);

        gemm_backward(blas, s.d_norm, g.w_gate + l * D_ff * D, s.d_gate, s.norm_out, w.cw.w_gate + l * D_ff * D, bt, D_ff, D, accum_grads, stream);
        gemm_backward(blas, s.proj_out, g.w_up + l * D_ff * D, s.d_up, s.norm_out, w.cw.w_up + l * D_ff * D, bt, D_ff, D, accum_grads, stream);
        add_residual_kernel<<<g_res, 256, 0, stream>>>(s.d_norm, s.d_norm, s.proj_out, bt * D);
        CUDA_CHECK(cudaGetLastError());

        rmsnorm_backward(s.d_x, g.ffn_norm + l * D, s.d_norm, s.saved_ffn_in, w.cw.ffn_norm + l * D, s.rstd_ln + bt, bt, D, stream);
        add_residual_kernel<<<g_res, 256, 0, stream>>>(s.d_x, s.d_x, s.x_next, bt * D);
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaMemcpyAsync(s.x_next, s.d_x, bt * D * sizeof(scalar_t), cudaMemcpyDeviceToDevice, stream));
        gemm_backward(blas, s.d_attn_out, g.wo + l * D * q_dim, s.d_x, s.attn_out, w.cw.wo + l * D * q_dim, bt, D, q_dim, accum_grads, stream);
        attention_backward(s.d_q, s.d_k, s.d_v, s.delta_buf, s.d_attn_out, s.attn_out, s.q_rot, s.k_rot, s.v_raw,
                           s.lse, B, T, H_q, H_kv, D_h, cfg.prefix_len, win, stream);

        rmsnorm_forward(s.norm_out, s.rstd_ln, layer_attn_in, w.cw.attn_norm + l * D, bt, D, cfg.rms_eps, stream);
        rope_qknorm_backward(s.dq_rot, g.q_norm + l * D_h, s.d_q, s.q_raw, w.cw.q_norm + l * D_h, s.rstd_q, B, T, H_q, D_h, cfg.rope_theta, stream);
        rope_qknorm_backward(s.dk_rot, g.k_norm + l * D_h, s.d_k, s.k_raw, w.cw.k_norm + l * D_h, s.rstd_k, B, T, H_kv, D_h, cfg.rope_theta, stream);

        gemm_backward(blas, s.d_norm, g.wq + l * q_dim * D, s.dq_rot, s.norm_out, w.cw.wq + l * q_dim * D, bt, q_dim, D, accum_grads, stream);
        gemm_backward(blas, s.proj_out, g.wk + l * kv_dim * D, s.dk_rot, s.norm_out, w.cw.wk + l * kv_dim * D, bt, kv_dim, D, accum_grads, stream);
        add_residual_kernel<<<g_res, 256, 0, stream>>>(s.d_norm, s.d_norm, s.proj_out, bt * D);
        CUDA_CHECK(cudaGetLastError());

        gemm_backward(blas, s.swiglu_out, g.wv + l * kv_dim * D, s.d_v, s.norm_out, w.cw.wv + l * kv_dim * D, bt, kv_dim, D, accum_grads, stream);
        add_residual_kernel<<<g_res, 256, 0, stream>>>(s.d_norm, s.d_norm, s.swiglu_out, bt * D);
        CUDA_CHECK(cudaGetLastError());

        rmsnorm_backward(s.d_x, g.attn_norm + l * D, s.d_norm, layer_attn_in, w.cw.attn_norm + l * D, s.rstd_ln, bt, D, stream);
        add_residual_kernel<<<g_res, 256, 0, stream>>>(s.d_x, s.d_x, s.x_next, bt * D);
        CUDA_CHECK(cudaGetLastError());
    }

    embed_scatter_grad_kernel<<<static_cast<unsigned int>(bt), 256, 0, stream>>>(g.tok_emb, s.d_x, input_tokens, bt, D);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

size_t V0Weights::total_floats(const V0Config& cfg) const {
    int64_t L = cfg.n_layers, D = cfg.d_model, D_ff = cfg.d_ff;
    int64_t q_dim = cfg.n_q_heads * cfg.d_head, kv_dim = cfg.n_kv_heads * cfg.d_head;
    return static_cast<size_t>(cfg.vocab_size * D + D +
           L * (2 * D + q_dim * D + 2 * kv_dim * D + D * q_dim + 2 * cfg.d_head + 2 * D_ff * D + D * D_ff));
}

void V0Grads::zero(const V0Config& cfg, cudaStream_t stream) {
    int64_t L = cfg.n_layers, D = cfg.d_model, D_ff = cfg.d_ff;
    int64_t q_dim = cfg.n_q_heads * cfg.d_head, kv_dim = cfg.n_kv_heads * cfg.d_head;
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

void v0_init_weights_and_grads(GpuArena& arena, const V0Config& cfg, V0Weights& w, V0Grads& g) {
    int64_t L = cfg.n_layers, D = cfg.d_model, D_ff = cfg.d_ff;
    int64_t q_dim = cfg.n_q_heads * cfg.d_head, kv_dim = cfg.n_kv_heads * cfg.d_head;
    float base_std = 0.02f, res_std = 0.02f / std::sqrt(2.0f * static_cast<float>(L));

    w.tok_emb = arena.alloc<float>({cfg.vocab_size, D}).data; w.final_norm = arena.alloc<float>({D}).data;
    w.attn_norm = arena.alloc<float>({L, D}).data; w.wq = arena.alloc<float>({L, q_dim, D}).data;
    w.wk = arena.alloc<float>({L, kv_dim, D}).data; w.wv = arena.alloc<float>({L, kv_dim, D}).data;
    w.wo = arena.alloc<float>({L, D, q_dim}).data; w.q_norm = arena.alloc<float>({L, cfg.d_head}).data;
    w.k_norm = arena.alloc<float>({L, cfg.d_head}).data; w.ffn_norm = arena.alloc<float>({L, D}).data;
    w.w_gate = arena.alloc<float>({L, D_ff, D}).data; w.w_up = arena.alloc<float>({L, D_ff, D}).data;
    w.w_down = arena.alloc<float>({L, D, D_ff}).data;

    g.tok_emb = arena.alloc<float>({cfg.vocab_size, D}).data; g.final_norm = arena.alloc<float>({D}).data;
    g.attn_norm = arena.alloc<float>({L, D}).data; g.wq = arena.alloc<float>({L, q_dim, D}).data;
    g.wk = arena.alloc<float>({L, kv_dim, D}).data; g.wv = arena.alloc<float>({L, kv_dim, D}).data;
    g.wo = arena.alloc<float>({L, D, q_dim}).data; g.q_norm = arena.alloc<float>({L, cfg.d_head}).data;
    g.k_norm = arena.alloc<float>({L, cfg.d_head}).data; g.ffn_norm = arena.alloc<float>({L, D}).data;
    g.w_gate = arena.alloc<float>({L, D_ff, D}).data; g.w_up = arena.alloc<float>({L, D_ff, D}).data;
    g.w_down = arena.alloc<float>({L, D, D_ff}).data;

    launch_init_normal(w.tok_emb, cfg.vocab_size * D, base_std, 101);
    launch_fill(w.final_norm, D, 1.0f); launch_fill(w.attn_norm, L * D, 1.0f);
    launch_init_normal(w.wq, L * q_dim * D, base_std, 102); launch_init_normal(w.wk, L * kv_dim * D, base_std, 103);
    launch_init_normal(w.wv, L * kv_dim * D, base_std, 104); launch_init_normal(w.wo, L * D * q_dim, res_std, 105);
    launch_fill(w.q_norm, L * cfg.d_head, 1.0f); launch_fill(w.k_norm, L * cfg.d_head, 1.0f);
    launch_fill(w.ffn_norm, L * D, 1.0f); launch_init_normal(w.w_gate, L * D_ff * D, base_std, 106);
    launch_init_normal(w.w_up, L * D_ff * D, base_std, 107); launch_init_normal(w.w_down, L * D * D_ff, res_std, 108);

    v0_alloc_compute_weights(arena, cfg, w, w.cw);
}

void v0_alloc_compute_weights(GpuArena& arena, const V0Config& cfg,
                              const V0Weights& master, V0ComputeWeights& cw) {
    if constexpr (!kUseBf16) {
        // FP32 build: the compute view is the master storage, retyped so the
        // bf16 branch below still type-checks when it is discarded.
        cw.tok_emb = reinterpret_cast<scalar_t*>(master.tok_emb);
        cw.final_norm = reinterpret_cast<scalar_t*>(master.final_norm);
        cw.attn_norm = reinterpret_cast<scalar_t*>(master.attn_norm);
        cw.wq = reinterpret_cast<scalar_t*>(master.wq);
        cw.wk = reinterpret_cast<scalar_t*>(master.wk);
        cw.wv = reinterpret_cast<scalar_t*>(master.wv);
        cw.wo = reinterpret_cast<scalar_t*>(master.wo);
        cw.q_norm = reinterpret_cast<scalar_t*>(master.q_norm);
        cw.k_norm = reinterpret_cast<scalar_t*>(master.k_norm);
        cw.ffn_norm = reinterpret_cast<scalar_t*>(master.ffn_norm);
        cw.w_gate = reinterpret_cast<scalar_t*>(master.w_gate);
        cw.w_up = reinterpret_cast<scalar_t*>(master.w_up);
        cw.w_down = reinterpret_cast<scalar_t*>(master.w_down);
    } else {
        int64_t L = cfg.n_layers, D = cfg.d_model, D_ff = cfg.d_ff;
        int64_t q_dim = cfg.n_q_heads * cfg.d_head, kv_dim = cfg.n_kv_heads * cfg.d_head;
        cw.tok_emb = arena.alloc<scalar_t>({cfg.vocab_size, D}).data;
        cw.final_norm = arena.alloc<scalar_t>({D}).data;
        cw.attn_norm = arena.alloc<scalar_t>({L, D}).data;
        cw.wq = arena.alloc<scalar_t>({L, q_dim, D}).data;
        cw.wk = arena.alloc<scalar_t>({L, kv_dim, D}).data;
        cw.wv = arena.alloc<scalar_t>({L, kv_dim, D}).data;
        cw.wo = arena.alloc<scalar_t>({L, D, q_dim}).data;
        cw.q_norm = arena.alloc<scalar_t>({L, cfg.d_head}).data;
        cw.k_norm = arena.alloc<scalar_t>({L, cfg.d_head}).data;
        cw.ffn_norm = arena.alloc<scalar_t>({L, D}).data;
        cw.w_gate = arena.alloc<scalar_t>({L, D_ff, D}).data;
        cw.w_up = arena.alloc<scalar_t>({L, D_ff, D}).data;
        cw.w_down = arena.alloc<scalar_t>({L, D, D_ff}).data;
        v0_sync_compute_weights(cfg, master, cw);
    }
}

void v0_sync_compute_weights(const V0Config& cfg, const V0Weights& master,
                             V0ComputeWeights& cw, cudaStream_t stream) {
    if constexpr (!kUseBf16) return;
    int64_t L = cfg.n_layers, D = cfg.d_model, D_ff = cfg.d_ff;
    int64_t q_dim = cfg.n_q_heads * cfg.d_head, kv_dim = cfg.n_kv_heads * cfg.d_head;
    cast_f32_to_scalar(cw.tok_emb, master.tok_emb, cfg.vocab_size * D, stream);
    cast_f32_to_scalar(cw.final_norm, master.final_norm, D, stream);
    cast_f32_to_scalar(cw.attn_norm, master.attn_norm, L * D, stream);
    cast_f32_to_scalar(cw.wq, master.wq, L * q_dim * D, stream);
    cast_f32_to_scalar(cw.wk, master.wk, L * kv_dim * D, stream);
    cast_f32_to_scalar(cw.wv, master.wv, L * kv_dim * D, stream);
    cast_f32_to_scalar(cw.wo, master.wo, L * D * q_dim, stream);
    cast_f32_to_scalar(cw.q_norm, master.q_norm, L * cfg.d_head, stream);
    cast_f32_to_scalar(cw.k_norm, master.k_norm, L * cfg.d_head, stream);
    cast_f32_to_scalar(cw.ffn_norm, master.ffn_norm, L * D, stream);
    cast_f32_to_scalar(cw.w_gate, master.w_gate, L * D_ff * D, stream);
    cast_f32_to_scalar(cw.w_up, master.w_up, L * D_ff * D, stream);
    cast_f32_to_scalar(cw.w_down, master.w_down, L * D * D_ff, stream);
}

void v0_sync_compute_weights(const V0Config& cfg, V0Weights& master, cudaStream_t stream) {
    v0_sync_compute_weights(cfg, master, master.cw, stream);
}

void v0_alloc_scratch(GpuArena& arena, const V0Config& cfg, int64_t B, int64_t T,
                      int64_t chunk_rows, V0Scratch& s) {
    int64_t L = cfg.n_layers, D = cfg.d_model, D_ff = cfg.d_ff;
    int64_t q_dim = cfg.n_q_heads * cfg.d_head, kv_dim = cfg.n_kv_heads * cfg.d_head, bt = B * T;

    s.x_cur = arena.alloc<scalar_t>({B, T, D}).data;
    s.x_next = arena.alloc<scalar_t>({B, T, D}).data;
    s.norm_out = arena.alloc<scalar_t>({B, T, D}).data;
    s.rstd_ln = arena.alloc<float>({2 * bt}).data;
    s.q_raw = arena.alloc<scalar_t>({B, T, q_dim}).data;
    s.k_raw = arena.alloc<scalar_t>({B, T, kv_dim}).data;
    s.v_raw = arena.alloc<scalar_t>({B, T, kv_dim}).data;
    s.q_rot = arena.alloc<scalar_t>({B, T, q_dim}).data;
    s.k_rot = arena.alloc<scalar_t>({B, T, kv_dim}).data;
    s.rstd_q = arena.alloc<float>({bt * cfg.n_q_heads}).data;
    s.rstd_k = arena.alloc<float>({bt * cfg.n_kv_heads}).data;
    s.attn_out = arena.alloc<scalar_t>({B, T, q_dim}).data;
    s.lse = arena.alloc<float>({B * cfg.n_q_heads * T}).data;
    s.proj_out = arena.alloc<scalar_t>({B, T, D}).data;
    s.gate = arena.alloc<scalar_t>({B, T, D_ff}).data;
    s.up = arena.alloc<scalar_t>({B, T, D_ff}).data;
    s.swiglu_out = arena.alloc<scalar_t>({B, T, D_ff}).data;

    s.saved_attn_in = arena.alloc<scalar_t>({L, bt, D}).data;
    s.saved_ffn_in = arena.alloc<scalar_t>({bt, D}).data;

    s.d_x = arena.alloc<scalar_t>({B, T, D}).data;
    s.d_norm = arena.alloc<scalar_t>({B, T, D}).data;
    s.d_q = arena.alloc<scalar_t>({B, T, q_dim}).data;
    s.d_k = arena.alloc<scalar_t>({B, T, kv_dim}).data;
    s.d_v = arena.alloc<scalar_t>({B, T, kv_dim}).data;
    s.dq_rot = arena.alloc<scalar_t>({B, T, q_dim}).data;
    s.dk_rot = arena.alloc<scalar_t>({B, T, kv_dim}).data;
    s.d_attn_out = arena.alloc<scalar_t>({B, T, q_dim}).data;
    s.d_gate = arena.alloc<scalar_t>({B, T, D_ff}).data;
    s.d_up = arena.alloc<scalar_t>({B, T, D_ff}).data;
    s.d_swiglu = arena.alloc<scalar_t>({B, T, D_ff}).data;
    s.delta_buf = arena.alloc<float>({B * cfg.n_q_heads * T}).data;
    s.ce_logits = arena.alloc<scalar_t>({chunk_rows * cfg.vocab_size}).data;
    s.d_w_emb_tmp = arena.alloc<float>({cfg.vocab_size * D}).data;
    s.d_w_emb_acc = arena.alloc<float>({cfg.vocab_size * D}).data;
    s.logits_f32 = arena.alloc<float>({cfg.vocab_size}).data;
    s.loss_val = arena.alloc<float>({1}).data;
}

void v0_forward_loss(const BlasContext& blas, const V0Config& cfg,
                     const V0Weights& w, V0Scratch& s,
                     const int32_t* input_tokens, const int32_t* target_tokens,
                     int64_t B, int64_t T, int64_t chunk_rows,
                     float* host_loss, cudaStream_t stream) {
    int64_t bt = B * T;
    run_forward_layers(blas, cfg, w, s, input_tokens, B, T, false, stream);
    rmsnorm_forward(s.norm_out, s.rstd_ln, s.x_cur, w.cw.final_norm, bt, cfg.d_model, cfg.rms_eps, stream);
    chunked_ce_forward_backward(blas, s.loss_val, s.d_norm, s.d_w_emb_acc, s.ce_logits,
                                s.d_w_emb_tmp, s.norm_out, w.cw.tok_emb, target_tokens,
                                bt, cfg.d_model, cfg.vocab_size, chunk_rows, stream);
    CUDA_CHECK(cudaMemcpyAsync(host_loss, s.loss_val, sizeof(float), cudaMemcpyDeviceToHost, stream));
}

void v0_forward_logits(const BlasContext& blas, const V0Config& cfg,
                       const V0Weights& w, V0Scratch& s,
                       const int32_t* input_tokens, int64_t T,
                       float* host_logits, cudaStream_t stream) {
    int64_t D = cfg.d_model;
    run_forward_layers(blas, cfg, w, s, input_tokens, 1, T, false, stream);
    rmsnorm_forward(s.norm_out, s.rstd_ln, s.x_cur, w.cw.final_norm, T, D, cfg.rms_eps, stream);
    const scalar_t* last_h = s.norm_out + (T - 1) * D;
    gemm_forward(blas, s.ce_logits, last_h, w.cw.tok_emb, 1, cfg.vocab_size, D, stream);

    stage_logits_f32(s.logits_f32, s.ce_logits, cfg.vocab_size, stream);
    CUDA_CHECK(cudaMemcpyAsync(host_logits, s.logits_f32,
                               static_cast<size_t>(cfg.vocab_size) * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

void v0_forward_backward(const BlasContext& blas, const V0Config& cfg,
                         const V0Weights& w, V0Grads& g, V0Scratch& s,
                         const int32_t* input_tokens, const int32_t* target_tokens,
                         int64_t B, int64_t T, int64_t chunk_rows,
                         float* host_loss, cudaStream_t stream, bool accum_grads) {
    int64_t D = cfg.d_model, bt = B * T, vd = cfg.vocab_size * D;

    if (!accum_grads) g.zero(cfg, stream);
    run_forward_layers(blas, cfg, w, s, input_tokens, B, T, true, stream);

    rmsnorm_forward(s.norm_out, s.rstd_ln, s.x_cur, w.cw.final_norm, bt, D, cfg.rms_eps, stream);
    chunked_ce_forward_backward(blas, s.loss_val, s.d_norm, s.d_w_emb_acc, s.ce_logits,
                                s.d_w_emb_tmp, s.norm_out, w.cw.tok_emb, target_tokens,
                                bt, D, cfg.vocab_size, chunk_rows, stream);
    accum_f32_kernel<<<static_cast<unsigned int>((vd + 255) / 256), 256, 0, stream>>>(g.tok_emb, s.d_w_emb_acc, vd);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(host_loss, s.loss_val, sizeof(float), cudaMemcpyDeviceToHost, stream));
    rmsnorm_backward(s.d_x, g.final_norm, s.d_norm, s.x_cur, w.cw.final_norm, s.rstd_ln, bt, D, stream);

    run_backward_layers(blas, cfg, w, g, s, input_tokens, B, T, accum_grads, stream);
}

static void v0_backbone_and_gather(const BlasContext& blas,
                                   const V0Config& vcfg, const V0Weights& vw, V0Scratch& vs,
                                   const int32_t* input_tokens,
                                   const int32_t* decide_pos, const int32_t* opt_pos,
                                   int64_t B, int64_t T, int64_t K,
                                   bool save_checkpoints, cudaStream_t stream,
                                   scalar_t*& q_state_buf, scalar_t*& opt_embs_buf) {
    int64_t D = vcfg.d_model, bt = B * T;
    run_forward_layers(blas, vcfg, vw, vs, input_tokens, B, T, save_checkpoints, stream);
    rmsnorm_forward(vs.norm_out, vs.rstd_ln, vs.x_cur, vw.cw.final_norm, bt, D, vcfg.rms_eps, stream);

    q_state_buf = vs.d_x;
    opt_embs_buf = vs.d_norm;
    gather_positions_kernel<<<static_cast<unsigned int>(B), 256, 0, stream>>>(q_state_buf, vs.norm_out, decide_pos, B, 1, T, D);
    gather_positions_kernel<<<static_cast<unsigned int>(B * K), 256, 0, stream>>>(opt_embs_buf, vs.norm_out, opt_pos, B, K, T, D);
    CUDA_CHECK(cudaGetLastError());
}

void v0_router_forward(const BlasContext& blas,
                       const V0Config& vcfg, const V0Weights& vw, V0Scratch& vs,
                       const RouterConfig& rcfg, const RouterWeights& rw, RouterScratch& rs,
                       const int32_t* d_tokens,
                       const int32_t* d_decide_pos,
                       const int32_t* d_opt_pos,
                       int64_t B, int64_t T, int64_t K,
                       cudaStream_t stream) {
    scalar_t* q_state_buf = nullptr;
    scalar_t* opt_embs_buf = nullptr;
    v0_backbone_and_gather(blas, vcfg, vw, vs, d_tokens, d_decide_pos, d_opt_pos,
                           B, T, K, false, stream, q_state_buf, opt_embs_buf);
    router_forward(blas, rcfg, rw, rs, q_state_buf, opt_embs_buf, B, K, stream);
}

void v0_router_forward_backward(const BlasContext& blas,
                                const V0Config& vcfg, const V0Weights& vw, V0Grads& vg, V0Scratch& vs,
                                const RouterConfig& rcfg, const RouterWeights& rw, RouterGrads& rg, RouterScratch& rs,
                                const int32_t* input_tokens,
                                const int32_t* decide_pos, const int32_t* opt_pos,
                                const int32_t* targets,
                                int64_t B, int64_t T, int64_t K,
                                float* host_loss, cudaStream_t stream) {
    int64_t D = vcfg.d_model, bt = B * T;

    vg.zero(vcfg, stream);
    scalar_t* q_state_buf = nullptr;
    scalar_t* opt_embs_buf = nullptr;
    v0_backbone_and_gather(blas, vcfg, vw, vs, input_tokens, decide_pos, opt_pos,
                           B, T, K, true, stream, q_state_buf, opt_embs_buf);

    router_forward_backward(blas, rcfg, rw, rg, rs, q_state_buf, opt_embs_buf, targets, B, K, host_loss, stream);

    CUDA_CHECK(cudaMemsetAsync(vs.d_norm, 0, bt * D * sizeof(scalar_t), stream));
    scatter_add_positions_kernel<<<static_cast<unsigned int>(B), 256, 0, stream>>>(vs.d_norm, rs.d_q_state, decide_pos, B, 1, T, D);
    scatter_add_positions_kernel<<<static_cast<unsigned int>(B * K), 256, 0, stream>>>(vs.d_norm, rs.d_x, opt_pos, B, K, T, D);
    CUDA_CHECK(cudaGetLastError());

    rmsnorm_backward(vs.d_x, vg.final_norm, vs.d_norm, vs.x_cur, vw.cw.final_norm, vs.rstd_ln, bt, D, stream);
    run_backward_layers(blas, vcfg, vw, vg, vs, input_tokens, B, T, false, stream);
}

} // namespace aphelion