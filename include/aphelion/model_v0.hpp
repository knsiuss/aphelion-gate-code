#pragma once

#include "aphelion/arena.hpp"
#include "aphelion/cuda_utils.hpp"
#include "aphelion/kernels.hpp"
#include "aphelion/precision.hpp"
#include "aphelion/router_head.hpp"
#include <cstdint>

namespace aphelion {

struct V0Config {
    int64_t n_layers    = 6;
    int64_t d_model     = 256;
    int64_t d_ff        = 768;
    int64_t n_q_heads   = 4;
    int64_t n_kv_heads  = 2;
    int64_t d_head      = 64;
    int64_t vocab_size  = 32768;
    int64_t max_seq_len = 512;
    int64_t prefix_len  = 0;
    int64_t swa_window  = 512;
    int64_t swa_period  = 4; // 3 local SWA layers : 1 global layer
    float   rms_eps     = 1e-6f;
    float   rope_theta  = 10000.0f;

    static V0Config proxy_15m() {
        return V0Config{};
    }

    static V0Config gatecore_200m() {
        V0Config c;
        c.n_layers    = 28;
        c.d_model     = 768;
        c.d_ff        = 2048;
        c.n_q_heads   = 12;
        c.n_kv_heads  = 4;
        c.d_head      = 64;
        c.vocab_size  = 32768;
        c.max_seq_len = 4096;
        c.swa_window  = 512;
        c.swa_period  = 4;
        return c;
    }
};

struct V0ComputeWeights {
    scalar_t* tok_emb = nullptr;
    scalar_t* final_norm = nullptr;
    scalar_t* attn_norm = nullptr;
    scalar_t* wq = nullptr;
    scalar_t* wk = nullptr;
    scalar_t* wv = nullptr;
    scalar_t* wo = nullptr;
    scalar_t* q_norm = nullptr;
    scalar_t* k_norm = nullptr;
    scalar_t* ffn_norm = nullptr;
    scalar_t* w_gate = nullptr;
    scalar_t* w_up = nullptr;
    scalar_t* w_down = nullptr;
};

struct V0Weights {
    float* tok_emb = nullptr;
    float* final_norm = nullptr;
    float* attn_norm = nullptr;
    float* wq = nullptr;
    float* wk = nullptr;
    float* wv = nullptr;
    float* wo = nullptr;
    float* q_norm = nullptr;
    float* k_norm = nullptr;
    float* ffn_norm = nullptr;
    float* w_gate = nullptr;
    float* w_up = nullptr;
    float* w_down = nullptr;

    V0ComputeWeights cw;

    size_t total_floats(const V0Config& cfg) const;
};

struct V0Grads {
    float* tok_emb = nullptr;
    float* final_norm = nullptr;
    float* attn_norm = nullptr;
    float* wq = nullptr;
    float* wk = nullptr;
    float* wv = nullptr;
    float* wo = nullptr;
    float* q_norm = nullptr;
    float* k_norm = nullptr;
    float* ffn_norm = nullptr;
    float* w_gate = nullptr;
    float* w_up = nullptr;
    float* w_down = nullptr;

    void zero(const V0Config& cfg, cudaStream_t stream = nullptr);
};

template <typename W, typename Fn>
inline void for_each_v0_weight(const V0Config& cfg, W& w, Fn&& fn) {
    int64_t L = cfg.n_layers, D = cfg.d_model, D_ff = cfg.d_ff;
    int64_t qd = cfg.n_q_heads * cfg.d_head, kvd = cfg.n_kv_heads * cfg.d_head;
    fn(w.tok_emb, cfg.vocab_size * D, 0.0f);
    fn(w.final_norm, D, 0.0f);
    fn(w.attn_norm, L * D, 0.0f);
    fn(w.wq, L * qd * D, 0.01f);
    fn(w.wk, L * kvd * D, 0.01f);
    fn(w.wv, L * kvd * D, 0.01f);
    fn(w.wo, L * D * qd, 0.01f);
    fn(w.q_norm, L * cfg.d_head, 0.0f);
    fn(w.k_norm, L * cfg.d_head, 0.0f);
    fn(w.ffn_norm, L * D, 0.0f);
    fn(w.w_gate, L * D_ff * D, 0.01f);
    fn(w.w_up, L * D_ff * D, 0.01f);
    fn(w.w_down, L * D * D_ff, 0.01f);
}

template <typename Fn>
inline void for_each_v0_param(const V0Config& cfg, V0Weights& w, V0Grads& g, Fn&& fn) {
    int64_t L = cfg.n_layers, D = cfg.d_model, D_ff = cfg.d_ff;
    int64_t qd = cfg.n_q_heads * cfg.d_head, kvd = cfg.n_kv_heads * cfg.d_head;
    fn(w.tok_emb, g.tok_emb, cfg.vocab_size * D, 0.0f);
    fn(w.final_norm, g.final_norm, D, 0.0f);
    fn(w.attn_norm, g.attn_norm, L * D, 0.0f);
    fn(w.wq, g.wq, L * qd * D, 0.01f);
    fn(w.wk, g.wk, L * kvd * D, 0.01f);
    fn(w.wv, g.wv, L * kvd * D, 0.01f);
    fn(w.wo, g.wo, L * D * qd, 0.01f);
    fn(w.q_norm, g.q_norm, L * cfg.d_head, 0.0f);
    fn(w.k_norm, g.k_norm, L * cfg.d_head, 0.0f);
    fn(w.ffn_norm, g.ffn_norm, L * D, 0.0f);
    fn(w.w_gate, g.w_gate, L * D_ff * D, 0.01f);
    fn(w.w_up, g.w_up, L * D_ff * D, 0.01f);
    fn(w.w_down, g.w_down, L * D * D_ff, 0.01f);
}

void v0_alloc_compute_weights(GpuArena& arena, const V0Config& cfg,
                              const V0Weights& master, V0ComputeWeights& cw);

void v0_sync_compute_weights(const V0Config& cfg, const V0Weights& master,
                             V0ComputeWeights& cw, cudaStream_t stream = nullptr);

void v0_sync_compute_weights(const V0Config& cfg, V0Weights& master,
                             cudaStream_t stream = nullptr);

struct V0Scratch {
    scalar_t* x_cur = nullptr;
    scalar_t* x_next = nullptr;
    scalar_t* norm_out = nullptr;
    float* rstd_ln = nullptr;
    scalar_t* q_raw = nullptr;
    scalar_t* k_raw = nullptr;
    scalar_t* v_raw = nullptr;
    scalar_t* q_rot = nullptr;
    scalar_t* k_rot = nullptr;
    float* rstd_q = nullptr;
    float* rstd_k = nullptr;
    float* rope_cos = nullptr;
    float* rope_sin = nullptr;
    scalar_t* attn_out = nullptr;
    float* lse = nullptr;
    scalar_t* proj_out = nullptr;
    scalar_t* gate = nullptr;
    scalar_t* up = nullptr;
    scalar_t* swiglu_out = nullptr;

    scalar_t* saved_attn_in = nullptr;
    scalar_t* saved_ffn_in = nullptr;

    scalar_t* d_x = nullptr;
    scalar_t* d_norm = nullptr;
    scalar_t* d_q = nullptr;
    scalar_t* d_k = nullptr;
    scalar_t* d_v = nullptr;
    scalar_t* dq_rot = nullptr;
    scalar_t* dk_rot = nullptr;
    scalar_t* d_attn_out = nullptr;
    scalar_t* d_gate = nullptr;
    scalar_t* d_up = nullptr;
    scalar_t* d_swiglu = nullptr;
    float* delta_buf = nullptr;
    scalar_t* ce_logits = nullptr;
    float* logits_f32 = nullptr;
    float* loss_val = nullptr;
};

void v0_init_weights_and_grads(GpuArena& arena, const V0Config& cfg,
                               V0Weights& w, V0Grads& g,
                               bool alloc_grads = true);

void v0_alloc_scratch(GpuArena& arena, const V0Config& cfg, int64_t B, int64_t T,
                      int64_t chunk_rows, V0Scratch& s,
                      bool training = true);

void v0_forward_loss(const BlasContext& blas, const V0Config& cfg,
                     const V0Weights& w, V0Scratch& s,
                     const int32_t* input_tokens, const int32_t* target_tokens,
                     int64_t B, int64_t T, int64_t chunk_rows,
                     float* host_loss, cudaStream_t stream = nullptr);

void v0_forward_logits(const BlasContext& blas, const V0Config& cfg,
                       const V0Weights& w, V0Scratch& s,
                       const int32_t* input_tokens, int64_t T,
                       float* host_logits, cudaStream_t stream = nullptr);

void v0_forward_backward(const BlasContext& blas, const V0Config& cfg,
                         const V0Weights& w, V0Grads& g, V0Scratch& s,
                         const int32_t* input_tokens, const int32_t* target_tokens,
                         int64_t B, int64_t T, int64_t chunk_rows,
                         float* host_loss, cudaStream_t stream = nullptr,
                         bool accum_grads = false,
                         float loss_scale = 1.0f);

void v0_router_forward_backward(const BlasContext& blas,
                                const V0Config& vcfg, const V0Weights& vw, V0Grads& vg, V0Scratch& vs,
                                const RouterConfig& rcfg, const RouterWeights& rw, RouterGrads& rg, RouterScratch& rs,
                                const int32_t* input_tokens,
                                const int32_t* decide_pos, const int32_t* opt_pos,
                                const int32_t* targets,
                                int64_t B, int64_t T, int64_t K,
                                float* host_loss, cudaStream_t stream = nullptr);

inline size_t estimate_v0_arena_bytes(const V0Config& cfg, int64_t B, int64_t T,
                                      int64_t chunk_rows, bool training = true,
                                      bool alloc_optim = true) {
    V0Weights tmp{};
    const size_t n_params = tmp.total_floats(cfg);
    size_t weight_floats_mult = 1ULL;
    if (training) weight_floats_mult += 1ULL;
    if (alloc_optim) weight_floats_mult += 2ULL;
    const size_t weight_bytes = n_params * (weight_floats_mult * sizeof(float) +
        (kUseLowPrec ? sizeof(scalar_t) : 0ULL));
    const int64_t L = cfg.n_layers, D = cfg.d_model, D_ff = cfg.d_ff;
    const int64_t q_dim = cfg.n_q_heads * cfg.d_head, kv_dim = cfg.n_kv_heads * cfg.d_head;
    const size_t bt = static_cast<size_t>(std::max<int64_t>(1, B * T));
    const size_t cr = static_cast<size_t>(std::max<int64_t>(1, chunk_rows));
    const size_t saved_per_layer = training
        ? (bt * static_cast<size_t>(5 * D + 2 * q_dim + 2 * kv_dim + 2 * D_ff) * sizeof(scalar_t)
           + bt * static_cast<size_t>(cfg.n_q_heads) * sizeof(float) * 2ULL
           + bt * static_cast<size_t>(D) * sizeof(float))
        : (bt * static_cast<size_t>(2 * D + 2 * q_dim + 2 * kv_dim + 2 * D_ff) * sizeof(scalar_t));
    const size_t ce_bytes = cr * static_cast<size_t>(cfg.vocab_size)
        * (sizeof(scalar_t) + sizeof(float)) * 2ULL;
    const size_t act_bytes = (training ? static_cast<size_t>(L) : 1ULL) * saved_per_layer
        + bt * static_cast<size_t>(D) * sizeof(float) * (training ? 8ULL : 3ULL)
        + ce_bytes;
    const size_t headroom = training ? (256ULL * 1024 * 1024) : (64ULL * 1024 * 1024);
    return align_up(weight_bytes + act_bytes + headroom);
}

void v0_router_prepare_inputs(const BlasContext& blas,
                              const V0Config& vcfg, const V0Weights& vw, V0Scratch& vs,
                              const int32_t* d_tokens,
                              const int32_t* d_decide_pos,
                              const int32_t* d_opt_pos,
                              scalar_t* d_q_state,
                              scalar_t* d_opt_embs,
                              int64_t B, int64_t T, int64_t K,
                              cudaStream_t stream = nullptr);

void v0_router_forward(const BlasContext& blas,
                       const V0Config& vcfg, const V0Weights& vw, V0Scratch& vs,
                       const RouterConfig& rcfg, const RouterWeights& rw, RouterScratch& rs,
                       const int32_t* d_tokens,
                       const int32_t* d_decide_pos,
                       const int32_t* d_opt_pos,
                       int64_t B, int64_t T, int64_t K,
                       cudaStream_t stream = nullptr);

} // namespace aphelion
