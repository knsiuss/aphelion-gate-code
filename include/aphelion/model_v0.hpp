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

    // Compute view of the master weights: typed aliases in FP32, dedicated
    // BF16 shadows that need a v0_sync_compute_weights() after every update.
    V0ComputeWeights cw;

    size_t total_floats(const V0Config& cfg) const;
};

void v0_alloc_compute_weights(GpuArena& arena, const V0Config& cfg,
                              const V0Weights& master, V0ComputeWeights& cw);

void v0_sync_compute_weights(const V0Config& cfg, const V0Weights& master,
                             V0ComputeWeights& cw, cudaStream_t stream = nullptr);

void v0_sync_compute_weights(const V0Config& cfg, V0Weights& master,
                             cudaStream_t stream = nullptr);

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
    scalar_t* attn_out = nullptr;
    float* lse = nullptr;
    scalar_t* proj_out = nullptr;
    scalar_t* gate = nullptr;
    scalar_t* up = nullptr;
    scalar_t* swiglu_out = nullptr;

    scalar_t* saved_attn_in = nullptr;
    scalar_t* saved_q_rot = nullptr;
    scalar_t* saved_k_rot = nullptr;
    scalar_t* saved_v = nullptr;
    scalar_t* saved_attn_out = nullptr;
    scalar_t* saved_ffn_in = nullptr;
    scalar_t* saved_gate = nullptr;
    scalar_t* saved_up = nullptr;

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
    float* d_w_emb_tmp = nullptr;
    float* d_w_emb_acc = nullptr;
    float* logits_f32 = nullptr; // staging for the host logits copy, f32 in every build
    float* loss_val = nullptr;
};

void v0_init_weights_and_grads(GpuArena& arena, const V0Config& cfg,
                               V0Weights& w, V0Grads& g);

void v0_alloc_scratch(GpuArena& arena, const V0Config& cfg, int64_t B, int64_t T,
                      int64_t chunk_rows, V0Scratch& s);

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
                         bool accum_grads = false);

void v0_router_forward_backward(const BlasContext& blas,
                                const V0Config& vcfg, const V0Weights& vw, V0Grads& vg, V0Scratch& vs,
                                const RouterConfig& rcfg, const RouterWeights& rw, RouterGrads& rg, RouterScratch& rs,
                                const int32_t* input_tokens,
                                const int32_t* decide_pos, const int32_t* opt_pos,
                                const int32_t* targets,
                                int64_t B, int64_t T, int64_t K,
                                float* host_loss, cudaStream_t stream = nullptr);

void v0_router_forward(const BlasContext& blas,
                       const V0Config& vcfg, const V0Weights& vw, V0Scratch& vs,
                       const RouterConfig& rcfg, const RouterWeights& rw, RouterScratch& rs,
                       const int32_t* d_tokens,
                       const int32_t* d_decide_pos,
                       const int32_t* d_opt_pos,
                       int64_t B, int64_t T, int64_t K,
                       cudaStream_t stream = nullptr);

} // namespace aphelion