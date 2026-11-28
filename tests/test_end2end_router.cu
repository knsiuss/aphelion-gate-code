#include "aphelion/arena.hpp"
#include "aphelion/cuda_utils.hpp"
#include "aphelion/kernels.hpp"
#include "aphelion/model_v0.hpp"
#include <cstdio>
#include <cstdlib>
#include <vector>

template <typename Fn>
void for_each_all_params(const aphelion::V0Config& vc, aphelion::V0Weights& vw, aphelion::V0Grads& vg,
                         const aphelion::RouterConfig& rc, aphelion::RouterWeights& rw, aphelion::RouterGrads& rg,
                         Fn&& fn) {
    int64_t L = vc.n_layers, D = vc.d_model, D_ff = vc.d_ff;
    int64_t qd = vc.n_q_heads * vc.d_head, kvd = vc.n_kv_heads * vc.d_head;
    fn(vw.tok_emb, vg.tok_emb, vc.vocab_size * D); fn(vw.final_norm, vg.final_norm, D);
    fn(vw.attn_norm, vg.attn_norm, L * D); fn(vw.wq, vg.wq, L * qd * D);
    fn(vw.wk, vg.wk, L * kvd * D); fn(vw.wv, vg.wv, L * kvd * D);
    fn(vw.wo, vg.wo, L * D * qd); fn(vw.q_norm, vg.q_norm, L * vc.d_head);
    fn(vw.k_norm, vg.k_norm, L * vc.d_head); fn(vw.ffn_norm, vg.ffn_norm, L * D);
    fn(vw.w_gate, vg.w_gate, L * D_ff * D); fn(vw.w_up, vg.w_up, L * D_ff * D);
    fn(vw.w_down, vg.w_down, L * D * D_ff);

    int64_t RL = rc.n_layers, RD = rc.d_model, RFF = rc.d_ff;
    fn(rw.attn_norm, rg.attn_norm, RL * RD); fn(rw.wq, rg.wq, RL * RD * RD);
    fn(rw.wk, rg.wk, RL * RD * RD); fn(rw.wv, rg.wv, RL * RD * RD); fn(rw.wo, rg.wo, RL * RD * RD);
    fn(rw.ffn_norm, rg.ffn_norm, RL * RD); fn(rw.w_gate, rg.w_gate, RL * RFF * RD);
    fn(rw.w_up, rg.w_up, RL * RFF * RD); fn(rw.w_down, rg.w_down, RL * RD * RFF);
    fn(rw.ptr_q_norm, rg.ptr_q_norm, RD); fn(rw.ptr_k_norm, rg.ptr_k_norm, RD);
    fn(rw.w_ptr_q, rg.w_ptr_q, RD * RD); fn(rw.w_ptr_k, rg.w_ptr_k, RD * RD);
}

int main() {
    aphelion::V0Config vcfg = aphelion::V0Config::proxy_15m();
    aphelion::RouterConfig rcfg;
    const int64_t B = 4, T = 64, K = 6;

    aphelion::GpuArena arena;
    arena.init(1024ULL * 1024 * 1024);
    aphelion::BlasContext blas;
    blas.init(arena.alloc_raw(8ULL * 1024 * 1024), 8ULL * 1024 * 1024);

    aphelion::V0Weights vw; aphelion::V0Grads vg; aphelion::V0Scratch vs;
    aphelion::v0_init_weights_and_grads(arena, vcfg, vw, vg);
    aphelion::v0_alloc_scratch(arena, vcfg, B, T, 8, vs);

    aphelion::RouterWeights rw; aphelion::RouterGrads rg; aphelion::RouterScratch rs;
    aphelion::router_init_weights_and_grads(arena, rcfg, rw, rg);
    aphelion::router_alloc_scratch(arena, rcfg, B, K, rs);

    int64_t total_p = static_cast<int64_t>(vw.total_floats(vcfg) + rw.total_floats(rcfg));
    float* d_m = arena.alloc<float>({total_p}).data;
    float* d_v = arena.alloc<float>({total_p}).data;

    std::vector<int32_t> h_tok(B * T), h_dec(B), h_opt(B * K), h_tgt = {2, 5, 0, 3};
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t t = 0; t < T; ++t) h_tok[b * T + t] = static_cast<int32_t>((b * 100 + t * 7 + 32) % vcfg.vocab_size);
        for (int64_t k = 0; k < K; ++k) h_opt[b * K + k] = static_cast<int32_t>(10 + k * 8);
        h_dec[b] = static_cast<int32_t>(T - 1);
    }

    auto d_tok = arena.alloc<int32_t>({B * T});
    auto d_dec = arena.alloc<int32_t>({B});
    auto d_opt = arena.alloc<int32_t>({B * K});
    auto d_tgt = arena.alloc<int32_t>({B});
    CUDA_CHECK(cudaMemcpy(d_tok.data, h_tok.data(), d_tok.nbytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dec.data, h_dec.data(), d_dec.nbytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_opt.data, h_opt.data(), d_opt.nbytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tgt.data, h_tgt.data(), d_tgt.nbytes(), cudaMemcpyHostToDevice));

    float loss0 = 0.0f, lossN = 0.0f;
    for (int step = 1; step <= 40; ++step) {
        float loss = 0.0f;
        aphelion::v0_router_forward_backward(blas, vcfg, vw, vg, vs, rcfg, rw, rg, rs,
                                             d_tok.data, d_dec.data, d_opt.data, d_tgt.data,
                                             B, T, K, &loss);
        CUDA_CHECK(cudaDeviceSynchronize());
        if (step == 1) loss0 = loss;
        lossN = loss;
        float *mp = d_m, *vp = d_v;
        for_each_all_params(vcfg, vw, vg, rcfg, rw, rg, [&](float* p, float* gr, int64_t n) {
            aphelion::adamw_step(p, mp, vp, gr, n, 1e-3f, 0.9f, 0.999f, 1e-8f, 0.0f, step);
            mp += n; vp += n;
        });
        aphelion::v0_sync_compute_weights(vcfg, vw);
        aphelion::router_sync_compute_weights(rcfg, rw, rw.cw);
    }

    std::printf("[%s] End-to-End Backbone+Router: loss %.4f -> %.4f\n",
                (lossN < 0.05f ? "PASS" : "FAIL"), loss0, lossN);
    blas.destroy();
    return (lossN < 0.05f) ? EXIT_SUCCESS : EXIT_FAILURE;
}