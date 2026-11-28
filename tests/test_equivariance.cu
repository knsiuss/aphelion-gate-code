#include "aphelion/arena.hpp"
#include "aphelion/cuda_utils.hpp"
#include "aphelion/kernels.hpp"
#include "aphelion/precision.hpp"
#include "aphelion/router_head.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

template <typename Fn>
void for_each_router_param(const aphelion::RouterConfig& c, aphelion::RouterWeights& w,
                           aphelion::RouterGrads& g, Fn&& fn) {
    int64_t L = c.n_layers, D = c.d_model, D_ff = c.d_ff;
    fn(w.attn_norm, g.attn_norm, L * D); fn(w.wq, g.wq, L * D * D);
    fn(w.wk, g.wk, L * D * D); fn(w.wv, g.wv, L * D * D); fn(w.wo, g.wo, L * D * D);
    fn(w.ffn_norm, g.ffn_norm, L * D); fn(w.w_gate, g.w_gate, L * D_ff * D);
    fn(w.w_up, g.w_up, L * D_ff * D); fn(w.w_down, g.w_down, L * D * D_ff);
    fn(w.ptr_q_norm, g.ptr_q_norm, D); fn(w.ptr_k_norm, g.ptr_k_norm, D);
    fn(w.w_ptr_q, g.w_ptr_q, D * D); fn(w.w_ptr_k, g.w_ptr_k, D * D);
}

int main() {
    aphelion::RouterConfig cfg;
    const int64_t B = 4, K = 8, D = cfg.d_model;

    aphelion::GpuArena arena;
    arena.init(256ULL * 1024 * 1024);
    aphelion::BlasContext blas;
    blas.init(arena.alloc_raw(8ULL * 1024 * 1024), 8ULL * 1024 * 1024);

    aphelion::RouterWeights w;
    aphelion::RouterGrads g;
    aphelion::router_init_weights_and_grads(arena, cfg, w, g);

    aphelion::RouterScratch s;
    aphelion::router_alloc_scratch(arena, cfg, B, K, s);

    int64_t n_params = static_cast<int64_t>(w.total_floats(cfg));
    float* d_m = arena.alloc<float>({n_params}).data;
    float* d_v = arena.alloc<float>({n_params}).data;

    std::vector<float> h_q(B * D), h_opts(B * K * D), h_opts_perm(B * K * D);
    for (int64_t i = 0; i < B * D; ++i) h_q[i] = std::sin(static_cast<float>(i) * 0.13f);
    for (int64_t i = 0; i < B * K * D; ++i) h_opts[i] = std::cos(static_cast<float>(i) * 0.07f);

    int perm[8] = {5, 2, 7, 0, 4, 1, 6, 3};
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t k = 0; k < K; ++k) {
            for (int64_t d = 0; d < D; ++d) {
                h_opts_perm[(b * K + k) * D + d] = h_opts[(b * K + perm[k]) * D + d];
            }
        }
    }

    auto d_q_f32 = arena.alloc<float>({B, D});
    auto d_opts_f32 = arena.alloc<float>({B, K, D});
    auto d_opts_perm_f32 = arena.alloc<float>({B, K, D});
    auto d_q = arena.alloc<aphelion::scalar_t>({B, D});
    auto d_opts = arena.alloc<aphelion::scalar_t>({B, K, D});
    auto d_opts_perm = arena.alloc<aphelion::scalar_t>({B, K, D});
    auto d_tgt = arena.alloc<int32_t>({B});

    CUDA_CHECK(cudaMemcpy(d_q_f32.data, h_q.data(), d_q_f32.nbytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_opts_f32.data, h_opts.data(), d_opts_f32.nbytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_opts_perm_f32.data, h_opts_perm.data(), d_opts_perm_f32.nbytes(), cudaMemcpyHostToDevice));
    aphelion::cast_f32_to_scalar(d_q.data, d_q_f32.data, B * D);
    aphelion::cast_f32_to_scalar(d_opts.data, d_opts_f32.data, B * K * D);
    aphelion::cast_f32_to_scalar(d_opts_perm.data, d_opts_perm_f32.data, B * K * D);

    // 1. Test permutation equivariance
    std::vector<float> l_orig(B * K), l_perm(B * K);
    aphelion::router_forward(blas, cfg, w, s, d_q.data, d_opts.data, B, K);
    CUDA_CHECK(cudaMemcpy(l_orig.data(), s.logits, B * K * sizeof(float), cudaMemcpyDeviceToHost));

    aphelion::router_forward(blas, cfg, w, s, d_q.data, d_opts_perm.data, B, K);
    CUDA_CHECK(cudaMemcpy(l_perm.data(), s.logits, B * K * sizeof(float), cudaMemcpyDeviceToHost));

    float max_diff = 0.0f;
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t k = 0; k < K; ++k) {
            max_diff = std::fmax(max_diff, std::fabs(l_perm[b * K + k] - l_orig[b * K + perm[k]]));
        }
    }
    float tol = aphelion::kUseBf16 ? 1e-2f : 1e-5f;
    std::printf("[%s] Permutation equivariance max_diff = %.3e\n",
                (max_diff < tol ? "PASS" : "FAIL"), max_diff);
    if (max_diff >= tol) return EXIT_FAILURE;

    // 2. Test routing training convergence (backward + AdamW)
    std::vector<int32_t> h_tgt = {3, 6, 1, 5};
    CUDA_CHECK(cudaMemcpy(d_tgt.data, h_tgt.data(), d_tgt.nbytes(), cudaMemcpyHostToDevice));
    float loss0 = 0.0f, lossN = 0.0f;
    for (int step = 1; step <= 120; ++step) {
        float loss = 0.0f;
        aphelion::router_forward_backward(blas, cfg, w, g, s, d_q.data, d_opts.data, d_tgt.data, B, K, &loss);
        CUDA_CHECK(cudaDeviceSynchronize());
        if (step == 1) loss0 = loss;
        lossN = loss;
        float *mp = d_m, *vp = d_v;
        for_each_router_param(cfg, w, g, [&](float* p, float* gr, int64_t n) {
            aphelion::adamw_step(p, mp, vp, gr, n, 3e-3f, 0.9f, 0.999f, 1e-8f, 0.0f, step);
            mp += n; vp += n;
        });
        aphelion::router_sync_compute_weights(cfg, w);
    }
    std::printf("[%s] Router train convergence: loss %.4f -> %.4f\n",
                (lossN < 0.05f ? "PASS" : "FAIL"), loss0, lossN);

    blas.destroy();
    return (lossN < 0.05f) ? EXIT_SUCCESS : EXIT_FAILURE;
}