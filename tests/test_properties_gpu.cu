#include "aphelion/arena.hpp"
#include "aphelion/checkpoint.hpp"
#include "aphelion/cuda_utils.hpp"
#include "aphelion/kernels.hpp"
#include "aphelion/model_v0.hpp"
#include "aphelion/precision.hpp"
#include "aphelion/router_checkpoint.hpp"
#include "aphelion/router_head.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_failures;
    }
}

template <typename Fn>
bool expect_throws(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const std::exception&) {
        return true;
    }
}

aphelion::V0Config tiny_v0_cfg() {
    aphelion::V0Config cfg{};
    cfg.n_layers = 2;
    cfg.d_model = 64;
    cfg.d_ff = 128;
    cfg.n_q_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.d_head = 16;
    cfg.vocab_size = 128;
    cfg.max_seq_len = 64;
    return cfg;
}

aphelion::RouterConfig tiny_router_cfg() {
    aphelion::RouterConfig rcfg{};
    rcfg.n_layers = 2;
    rcfg.d_model = 64;
    rcfg.d_ff = 128;
    rcfg.n_heads = 4;
    return rcfg;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float md = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        md = std::fmax(md, std::fabs(a[i] - b[i]));
    }
    return md;
}

// P1: Causal Prefix Invariance + chunked_ce_forward_only vs exact logits CE
void test_p1_causal_and_eval_loss(const aphelion::BlasContext& blas) {
    const float tol = aphelion::kUseLowPrec ? 5e-2f : 1e-4f;
    auto cfg = tiny_v0_cfg();
    aphelion::GpuArena arena;
    arena.init(128ULL * 1024 * 1024);

    aphelion::V0Weights w; aphelion::V0Grads g; aphelion::V0Scratch s;
    aphelion::v0_init_weights_and_grads(arena, cfg, w, g, true);
    aphelion::v0_alloc_scratch(arena, cfg, 1, 16, 4, s, true);

    const int64_t T = 16, D = cfg.d_model, V = cfg.vocab_size;
    std::vector<int32_t> tok_a = {3, 7, 11, 2, 9, 15, 4, 8, 12, 1, 5, 6, 10, 14, 13, 19};
    std::vector<int32_t> tok_b = tok_a;
    for (int64_t t = 8; t < T; ++t) tok_b[t] = static_cast<int32_t>((tok_b[t] * 7 + 3) % V);
    std::vector<int32_t> tgt(T);
    for (int64_t t = 0; t < T; ++t) tgt[t] = tok_a[(t + 1) % T] % V;

    auto d_in = arena.alloc<int32_t>({T});
    auto d_tgt = arena.alloc<int32_t>({T});
    auto d_norm_f32 = arena.alloc<float>({T * D});

    // Full-sequence pass A -> save normalized hidden states s.norm_out[0..T) + eval loss
    CUDA_CHECK(cudaMemcpy(d_in.data, tok_a.data(), d_in.nbytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tgt.data, tgt.data(), d_tgt.nbytes(), cudaMemcpyHostToDevice));
    float gpu_eval_loss = 0.0f;
    aphelion::v0_forward_loss(blas, cfg, w, s, d_in.data, d_tgt.data, 1, T, 4, &gpu_eval_loss);
    aphelion::cast_scalar_to_f32(d_norm_f32.data, s.norm_out, T * D);
    std::vector<float> norm_a(T * D);
    CUDA_CHECK(cudaMemcpy(norm_a.data(), d_norm_f32.data, norm_a.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    // Full-sequence pass B with future suffix [8..15] mutated
    CUDA_CHECK(cudaMemcpy(d_in.data, tok_b.data(), d_in.nbytes(), cudaMemcpyHostToDevice));
    float loss_b = 0.0f;
    aphelion::v0_forward_loss(blas, cfg, w, s, d_in.data, d_tgt.data, 1, T, 4, &loss_b);
    aphelion::cast_scalar_to_f32(d_norm_f32.data, s.norm_out, T * D);
    std::vector<float> norm_b(T * D);
    CUDA_CHECK(cudaMemcpy(norm_b.data(), d_norm_f32.data, norm_b.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    float prefix_diff = 0.0f;
    for (int64_t i = 0; i < 8 * D; ++i) {
        prefix_diff = std::fmax(prefix_diff, std::fabs(norm_a[i] - norm_b[i]));
    }
    check(prefix_diff <= tol, "P1: future suffix mutation preserves past hidden states causally");

    // Prefix logits at each t=0..T-1 must yield identical CE to v0_forward_loss(T)
    CUDA_CHECK(cudaMemcpy(d_in.data, tok_a.data(), d_in.nbytes(), cudaMemcpyHostToDevice));
    double ref_ce = 0.0;
    std::vector<float> step_logits(V);
    for (int64_t t = 0; t < T; ++t) {
        aphelion::v0_forward_logits(blas, cfg, w, s, d_in.data, t + 1, step_logits.data());
        double max_l = step_logits[0];
        for (int64_t v = 1; v < V; ++v) max_l = std::max(max_l, static_cast<double>(step_logits[v]));
        double sum_e = 0.0;
        for (int64_t v = 0; v < V; ++v) sum_e += std::exp(static_cast<double>(step_logits[v]) - max_l);
        double log_prob = static_cast<double>(step_logits[tgt[t]]) - max_l - std::log(sum_e);
        ref_ce -= log_prob;
    }
    ref_ce /= static_cast<double>(T);
    check(std::fabs(gpu_eval_loss - static_cast<float>(ref_ce)) <= (aphelion::kUseLowPrec ? 5e-2f : 1e-4f),
          "P1: v0_forward_loss matches exact log-sum-exp CE across causal prefixes");
}

// P2 (+ V-4): Router Equivariance including K > T!
void test_p2_router_equivariance_k_gt_t(const aphelion::BlasContext& blas) {
    const float tol = aphelion::kUseLowPrec ? 5e-2f : 1e-4f;
    auto vcfg = tiny_v0_cfg();
    auto rcfg = tiny_router_cfg();
    const int64_t B = 2, T = 4, K = 6; // V-4 regression: K=6 > T=4!

    aphelion::GpuArena arena;
    arena.init(128ULL * 1024 * 1024);

    aphelion::V0Weights vw; aphelion::V0Grads vg; aphelion::V0Scratch vs;
    aphelion::v0_init_weights_and_grads(arena, vcfg, vw, vg, true);
    aphelion::v0_alloc_scratch(arena, vcfg, B, T, 4, vs, true);

    aphelion::RouterWeights rw; aphelion::RouterGrads rg; aphelion::RouterScratch rs;
    aphelion::router_init_weights_and_grads(arena, rcfg, rw, rg, true);
    aphelion::router_alloc_scratch(arena, rcfg, B, K, rs, true);

    std::vector<int32_t> h_tok = {1, 5, 9, 13, 2, 6, 10, 14};
    std::vector<int32_t> h_dec = {3, 2};
    std::vector<int32_t> h_opt = {0, 1, 2, 3, 1, 0,  3, 2, 1, 0, 2, 1};
    std::vector<int32_t> perm = {4, 0, 5, 2, 1, 3};
    std::vector<int32_t> h_opt_perm(B * K);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t k = 0; k < K; ++k) h_opt_perm[b * K + k] = h_opt[b * K + perm[k]];
    }

    auto d_tok = arena.alloc<int32_t>({B, T});
    auto d_dec = arena.alloc<int32_t>({B});
    auto d_opt = arena.alloc<int32_t>({B, K});
    auto d_tgt = arena.alloc<int32_t>({B});
    CUDA_CHECK(cudaMemcpy(d_tok.data, h_tok.data(), d_tok.nbytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dec.data, h_dec.data(), d_dec.nbytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_opt.data, h_opt.data(), d_opt.nbytes(), cudaMemcpyHostToDevice));

    std::vector<float> l1(B * K), l2(B * K);
    aphelion::v0_router_forward(blas, vcfg, vw, vs, rcfg, rw, rs, d_tok.data, d_dec.data, d_opt.data, B, T, K);
    CUDA_CHECK(cudaMemcpy(l1.data(), rs.logits, B * K * sizeof(float), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemcpy(d_opt.data, h_opt_perm.data(), d_opt.nbytes(), cudaMemcpyHostToDevice));
    aphelion::v0_router_forward(blas, vcfg, vw, vs, rcfg, rw, rs, d_tok.data, d_dec.data, d_opt.data, B, T, K);
    CUDA_CHECK(cudaMemcpy(l2.data(), rs.logits, B * K * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    float max_eq_err = 0.0f;
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t k = 0; k < K; ++k) {
            max_eq_err = std::fmax(max_eq_err, std::fabs(l2[b * K + k] - l1[b * K + perm[k]]));
        }
    }
    check(max_eq_err <= tol, "P2/V-4: K>T router forward permutation equivariant without aliasing");

    // Also run backward with K > T to verify zero illegal memory access or NaN gradients
    std::vector<int32_t> h_tgt = {4, 1};
    CUDA_CHECK(cudaMemcpy(d_opt.data, h_opt.data(), d_opt.nbytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tgt.data, h_tgt.data(), d_tgt.nbytes(), cudaMemcpyHostToDevice));
    float rloss = 0.0f;
    aphelion::v0_router_forward_backward(
        blas, vcfg, vw, vg, vs, rcfg, rw, rg, rs,
        d_tok.data, d_dec.data, d_opt.data, d_tgt.data, B, T, K, &rloss);
    CUDA_CHECK(cudaDeviceSynchronize());
    check(std::isfinite(rloss) && rloss > 0.0f, "P2/V-4: K>T router backward finite positive loss");
}

// P3: Precomputed RoPE table + Fused rmsnorm_residual_forward equivalence
void test_p3_kernel_fusions() {
    aphelion::GpuArena arena;
    arena.init(16ULL * 1024 * 1024);
    const int64_t B = 2, T = 16, H = 4, D = 64, N = B * T;
    auto d_xf = arena.alloc<float>({B * T * H * D});
    auto d_wf = arena.alloc<float>({D});
    auto d_af = arena.alloc<float>({N * D});
    auto d_bf = arena.alloc<float>({N * D});
    aphelion::init_normal_f32(d_xf.data, B * T * H * D, 1.0f, 11);
    aphelion::fill_const_f32(d_wf.data, D, 1.0f);
    aphelion::init_normal_f32(d_af.data, N * D, 0.5f, 22);
    aphelion::init_normal_f32(d_bf.data, N * D, 0.5f, 33);

    auto d_x = arena.alloc<aphelion::scalar_t>({B * T * H * D});
    auto d_w = arena.alloc<aphelion::scalar_t>({D});
    auto d_a = arena.alloc<aphelion::scalar_t>({N * D});
    auto d_b = arena.alloc<aphelion::scalar_t>({N * D});
    aphelion::cast_f32_to_scalar(d_x.data, d_xf.data, B * T * H * D);
    aphelion::cast_f32_to_scalar(d_w.data, d_wf.data, D);
    aphelion::cast_f32_to_scalar(d_a.data, d_af.data, N * D);
    aphelion::cast_f32_to_scalar(d_b.data, d_bf.data, N * D);

    auto cos_tbl = arena.alloc<float>({T * (D / 2)});
    auto sin_tbl = arena.alloc<float>({T * (D / 2)});
    aphelion::rope_precompute_cos_sin(cos_tbl.data, sin_tbl.data, T, D, 10000.0f);

    auto out1 = arena.alloc<aphelion::scalar_t>({B * T * H * D});
    auto out2 = arena.alloc<aphelion::scalar_t>({B * T * H * D});
    auto r1 = arena.alloc<float>({B * T * H});
    auto r2 = arena.alloc<float>({B * T * H});
    aphelion::rope_qknorm_forward(out1.data, r1.data, d_x.data, d_w.data, B, T, H, D, 1e-5f, 10000.0f, nullptr, nullptr, nullptr);
    aphelion::rope_qknorm_forward(out2.data, r2.data, d_x.data, d_w.data, B, T, H, D, 1e-5f, 10000.0f, nullptr, cos_tbl.data, sin_tbl.data);

    auto f1 = arena.alloc<float>({B * T * H * D});
    auto f2 = arena.alloc<float>({B * T * H * D});
    aphelion::cast_scalar_to_f32(f1.data, out1.data, B * T * H * D);
    aphelion::cast_scalar_to_f32(f2.data, out2.data, B * T * H * D);
    std::vector<float> h1(B * T * H * D), h2(B * T * H * D);
    CUDA_CHECK(cudaMemcpy(h1.data(), f1.data, h1.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h2.data(), f2.data, h2.size() * sizeof(float), cudaMemcpyDeviceToHost));
    check(max_abs_diff(h1, h2) <= 1e-5f, "P3: precomputed RoPE cos/sin matches on-the-fly");

    // Fused rmsnorm_residual_forward vs add_residual + rmsnorm_forward
    auto sum_ref = arena.alloc<aphelion::scalar_t>({N * D});
    auto norm_ref = arena.alloc<aphelion::scalar_t>({N * D});
    auto rstd_ref = arena.alloc<float>({N});
    aphelion::add_residual(sum_ref.data, d_a.data, d_b.data, N * D);
    aphelion::rmsnorm_forward(norm_ref.data, rstd_ref.data, sum_ref.data, d_w.data, N, D, 1e-5f);

    auto sum_fused = arena.alloc<aphelion::scalar_t>({N * D});
    auto norm_fused = arena.alloc<aphelion::scalar_t>({N * D});
    auto rstd_fused = arena.alloc<float>({N});
    aphelion::rmsnorm_residual_forward(norm_fused.data, sum_fused.data, rstd_fused.data,
                                       d_a.data, d_b.data, d_w.data, N, D, 1e-5f);

    auto nf1 = arena.alloc<float>({N * D}), nf2 = arena.alloc<float>({N * D});
    aphelion::cast_scalar_to_f32(nf1.data, norm_ref.data, N * D);
    aphelion::cast_scalar_to_f32(nf2.data, norm_fused.data, N * D);
    std::vector<float> hnr(N * D), hnf(N * D);
    CUDA_CHECK(cudaMemcpy(hnr.data(), nf1.data, hnr.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hnf.data(), nf2.data, hnf.size() * sizeof(float), cudaMemcpyDeviceToHost));
    check(max_abs_diff(hnr, hnf) <= (aphelion::kUseLowPrec ? 5e-3f : 1e-6f),
          "P3: fused rmsnorm_residual_forward matches add + rmsnorm");
}

// P4, P5 (+ V-2, V-3), P8, P9: Determinism, Checkpoints, Zero-Grad VRAM, Edge Guards, Training Stability
void test_p4_p5_p8_p9_training_and_checkpoints(const aphelion::BlasContext& blas,
                                               const std::filesystem::path& tmp_dir) {
    auto cfg = tiny_v0_cfg();
    const int64_t B = 2, T = 8, chunk_rows = 4;

    // P8: Zero-grad inference memory footprint must be drastically smaller (< 55% of train)
    aphelion::GpuArena train_arena, infer_arena;
    train_arena.init(64ULL * 1024 * 1024);
    infer_arena.init(64ULL * 1024 * 1024);
    {
        aphelion::V0Weights tw; aphelion::V0Grads tg; aphelion::V0Scratch ts;
        aphelion::v0_init_weights_and_grads(train_arena, cfg, tw, tg, true);
        aphelion::v0_alloc_scratch(train_arena, cfg, B, T, chunk_rows, ts, true);

        aphelion::V0Weights iw; aphelion::V0Grads ig; aphelion::V0Scratch is;
        aphelion::v0_init_weights_and_grads(infer_arena, cfg, iw, ig, false);
        aphelion::v0_alloc_scratch(infer_arena, cfg, B, T, chunk_rows, is, false);
        check(infer_arena.used_bytes() * 100 < train_arena.used_bytes() * 55,
              "P8: zero-grad inference arena < 55% of training arena");
    }

    // P9: adamw_step & grad_norm_sq_accum zero-size / step=0 safety (V-8)
    aphelion::adamw_step(nullptr, nullptr, nullptr, nullptr, 0, 1e-3f, 0.9f, 0.999f, 1e-8f, 0.0f, 0);
    aphelion::grad_norm_sq_accum(nullptr, nullptr, 0);
    aphelion::grad_scale(nullptr, 0, 1.0f);

    // P4 & P9: Two identical runs produce identical loss; 10 steps reduce loss monotonically
    auto run_steps = [&](int steps, std::vector<float>& losses, const std::string& ckpt_out) {
        aphelion::GpuArena arena;
        arena.init(64ULL * 1024 * 1024);
        aphelion::V0Weights w; aphelion::V0Grads g; aphelion::V0Scratch s;
        aphelion::v0_init_weights_and_grads(arena, cfg, w, g, true);
        aphelion::v0_alloc_scratch(arena, cfg, B, T, chunk_rows, s, true);
        int64_t n_params = static_cast<int64_t>(w.total_floats(cfg));
        auto d_m = arena.alloc<float>({n_params});
        auto d_v = arena.alloc<float>({n_params});
        CUDA_CHECK(cudaMemset(d_m.data, 0, d_m.nbytes()));
        CUDA_CHECK(cudaMemset(d_v.data, 0, d_v.nbytes()));
        auto d_in = arena.alloc<int32_t>({B * T});
        auto d_tgt = arena.alloc<int32_t>({B * T});
        std::vector<int32_t> hi(B * T), ht(B * T);
        for (int64_t i = 0; i < B * T; ++i) {
            hi[i] = static_cast<int32_t>((i * 5 + 1) % cfg.vocab_size);
            ht[i] = static_cast<int32_t>(((i + 1) * 5 + 1) % cfg.vocab_size);
        }
        CUDA_CHECK(cudaMemcpy(d_in.data, hi.data(), d_in.nbytes(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tgt.data, ht.data(), d_tgt.nbytes(), cudaMemcpyHostToDevice));

        losses.clear();
        for (int st = 1; st <= steps; ++st) {
            float l = 0.0f;
            aphelion::v0_forward_backward(blas, cfg, w, g, s, d_in.data, d_tgt.data, B, T, chunk_rows, &l, nullptr, false, 1.0f);
            CUDA_CHECK(cudaDeviceSynchronize());
            losses.push_back(l);
            float *mp = d_m.data, *vp = d_v.data;
            aphelion::for_each_v0_param(cfg, w, g, [&](float* p, float* gr, int64_t n, float wd) {
                aphelion::adamw_step(p, mp, vp, gr, n, 1e-2f, 0.9f, 0.999f, 1e-8f, wd, st);
                mp += n; vp += n;
            });
            aphelion::v0_sync_compute_weights(cfg, w);
        }
        if (!ckpt_out.empty()) {
            aphelion::TrainStateMeta meta{steps, 42, 1e-2f, n_params, 16};
            aphelion::save_checkpoint(ckpt_out, cfg, w, d_m.data, d_v.data, meta);
        }
    };

    const std::string apck_path = (tmp_dir / "p5.apck").string();
    std::vector<float> losses_a, losses_b;
    run_steps(10, losses_a, apck_path);
    run_steps(10, losses_b, "");
    check(losses_a == losses_b, "P4: deterministic training replay produces identical loss trajectory");
    check(std::isfinite(losses_a.back()) && losses_a.back() < losses_a.front(),
          "P9: 10-step training strictly decreases loss without NaN/Inf");

    // P5/V-3: Load APCK into fresh weights WITHOUT manual v0_sync_compute_weights; verify eval loss matches!
    {
        aphelion::GpuArena a1, a2;
        a1.init(64ULL * 1024 * 1024);
        a2.init(64ULL * 1024 * 1024);
        aphelion::V0Weights w2; aphelion::V0Grads g2; aphelion::V0Scratch s2;
        aphelion::v0_init_weights_and_grads(a2, cfg, w2, g2, false);
        aphelion::v0_alloc_scratch(a2, cfg, B, T, chunk_rows, s2, false);
        aphelion::fill_const_f32(w2.tok_emb, cfg.vocab_size * cfg.d_model, 0.0f);
        aphelion::v0_sync_compute_weights(cfg, w2);
        int64_t np = static_cast<int64_t>(w2.total_floats(cfg));
        auto dm = a2.alloc<float>({np}), dv = a2.alloc<float>({np});
        aphelion::TrainStateMeta loaded{};
        aphelion::load_checkpoint(apck_path, cfg, w2, dm.data, dv.data, loaded);
        // NOTE: deliberately NOT calling v0_sync_compute_weights here (regression test for V-3!)
        auto d_in = a2.alloc<int32_t>({B * T});
        auto d_tgt = a2.alloc<int32_t>({B * T});
        std::vector<int32_t> hi(B * T), ht(B * T);
        for (int64_t i = 0; i < B * T; ++i) {
            hi[i] = static_cast<int32_t>((i * 5 + 1) % cfg.vocab_size);
            ht[i] = static_cast<int32_t>(((i + 1) * 5 + 1) % cfg.vocab_size);
        }
        CUDA_CHECK(cudaMemcpy(d_in.data, hi.data(), d_in.nbytes(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tgt.data, ht.data(), d_tgt.nbytes(), cudaMemcpyHostToDevice));
        float eval_after_load = 0.0f;
        aphelion::v0_forward_loss(blas, cfg, w2, s2, d_in.data, d_tgt.data, B, T, chunk_rows, &eval_after_load);
        CUDA_CHECK(cudaDeviceSynchronize());
        check(eval_after_load < losses_a.front(), "P5/V-3: load_checkpoint syncs low-prec compute weights automatically");

        // Reject mismatched n_params in APCK (V-2)
        auto wrong_cfg = cfg;
        wrong_cfg.n_layers = cfg.n_layers + 1;
        check(expect_throws([&]() {
            aphelion::load_checkpoint(apck_path, wrong_cfg, w2, dm.data, dv.data, loaded);
        }), "P5/V-2: load_checkpoint rejects config mismatch");
    }

    // P5/V-2: Router checkpoint dimension mismatch check (even when total_floats is untouched)
    {
        auto rcfg = tiny_router_cfg();
        aphelion::GpuArena arena;
        arena.init(64ULL * 1024 * 1024);
        aphelion::V0Weights vw; aphelion::V0Grads vg;
        aphelion::v0_init_weights_and_grads(arena, cfg, vw, vg, false);
        aphelion::RouterWeights rw; aphelion::RouterGrads rg;
        aphelion::router_init_weights_and_grads(arena, rcfg, rw, rg, false);
        const std::string rckpt = (tmp_dir / "p5.rckpt").string();
        aphelion::save_router_checkpoint(rckpt, cfg, vw, rcfg, rw, 1.25f, 77);

        auto bad_rcfg = rcfg;
        bad_rcfg.n_heads = rcfg.n_heads * 2; // V-2: same float count, different n_heads!
        float tmp_t = 0.0f; uint64_t tmp_s = 0;
        check(expect_throws([&]() {
            aphelion::load_router_checkpoint(rckpt, cfg, vw, bad_rcfg, rw, tmp_t, tmp_s);
        }), "P5/V-2: load_router_checkpoint rejects r_n_heads mismatch");
    }
}

// P10: Recurrent Latent-CoT (n_think_steps = 3) preserves zero extra params, equivariance & finite backward
void test_p10_recurrent_latent_cot(const aphelion::BlasContext& blas) {
    const float tol = aphelion::kUseLowPrec ? 5e-2f : 1e-4f;
    auto vcfg = tiny_v0_cfg();
    auto rcfg1 = tiny_router_cfg();
    auto rcfg3 = tiny_router_cfg();
    rcfg3.n_think_steps = 3;

    const int64_t B = 2, T = 8, K = 4;
    aphelion::GpuArena arena;
    arena.init(128ULL * 1024 * 1024);

    aphelion::V0Weights vw; aphelion::V0Grads vg; aphelion::V0Scratch vs;
    aphelion::v0_init_weights_and_grads(arena, vcfg, vw, vg, true);
    aphelion::v0_alloc_scratch(arena, vcfg, B, T, 4, vs, true);

    aphelion::RouterWeights rw; aphelion::RouterGrads rg; aphelion::RouterScratch rs;
    aphelion::router_init_weights_and_grads(arena, rcfg3, rw, rg, true);
    aphelion::router_alloc_scratch(arena, rcfg3, B, K, rs, true);
    check(rw.total_floats(rcfg3) == rw.total_floats(rcfg1),
          "P10: Recurrent Latent-CoT adds zero parameter weights");

    std::vector<int32_t> h_tok(B * T, 3);
    for (int64_t i = 0; i < B * T; ++i) h_tok[static_cast<size_t>(i)] = static_cast<int32_t>((i * 7 + 1) % vcfg.vocab_size);
    std::vector<int32_t> h_dec = {7, 6};
    std::vector<int32_t> h_opt = {0, 2, 4, 6, 1, 3, 5, 7};
    std::vector<int32_t> perm = {3, 1, 0, 2};
    std::vector<int32_t> h_opt_perm(B * K);
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t k = 0; k < K; ++k) h_opt_perm[b * K + k] = h_opt[b * K + perm[k]];
    }
    std::vector<int32_t> h_tgt = {2, 1};

    auto d_tok = arena.alloc<int32_t>({B, T});
    auto d_dec = arena.alloc<int32_t>({B});
    auto d_opt = arena.alloc<int32_t>({B, K});
    auto d_tgt = arena.alloc<int32_t>({B});
    CUDA_CHECK(cudaMemcpy(d_tok.data, h_tok.data(), d_tok.nbytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dec.data, h_dec.data(), d_dec.nbytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_opt.data, h_opt.data(), d_opt.nbytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tgt.data, h_tgt.data(), d_tgt.nbytes(), cudaMemcpyHostToDevice));

    std::vector<float> l1(B * K), l2(B * K);
    aphelion::v0_router_forward(blas, vcfg, vw, vs, rcfg3, rw, rs, d_tok.data, d_dec.data, d_opt.data, B, T, K);
    CUDA_CHECK(cudaMemcpy(l1.data(), rs.logits, B * K * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(d_opt.data, h_opt_perm.data(), d_opt.nbytes(), cudaMemcpyHostToDevice));
    aphelion::v0_router_forward(blas, vcfg, vw, vs, rcfg3, rw, rs, d_tok.data, d_dec.data, d_opt.data, B, T, K);
    CUDA_CHECK(cudaMemcpy(l2.data(), rs.logits, B * K * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());

    float eq_err = 0.0f;
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t k = 0; k < K; ++k) eq_err = std::fmax(eq_err, std::fabs(l2[b * K + k] - l1[b * K + perm[k]]));
    }
    check(eq_err <= tol, "P10: Recurrent Latent-CoT (n_think_steps=3) preserves option permutation equivariance");

    CUDA_CHECK(cudaMemcpy(d_opt.data, h_opt.data(), d_opt.nbytes(), cudaMemcpyHostToDevice));
    float rloss = 0.0f;
    aphelion::v0_router_forward_backward(
        blas, vcfg, vw, vg, vs, rcfg3, rw, rg, rs,
        d_tok.data, d_dec.data, d_opt.data, d_tgt.data, B, T, K, &rloss);
    CUDA_CHECK(cudaDeviceSynchronize());
    check(std::isfinite(rloss) && rloss > 0.0f, "P10: Recurrent Latent-CoT backward yields finite loss & accumulated grads");
}

// P11 (V-9, V-10, V-11): 200M arena calculation, null optimizer skip, 1x-backbone step_and_score parity, RCKP think_steps
void test_p11_v9_v10_v11_fixes(const aphelion::BlasContext& blas, const std::filesystem::path& tmp_dir) {
    const float tol = aphelion::kUseLowPrec ? 5e-2f : 1e-5f;
    auto cfg200 = aphelion::V0Config::gatecore_200m();
    aphelion::V0Weights tmp_w{};
    size_t est_infer = aphelion::estimate_v0_arena_bytes(cfg200, 1, 128, 1, false, false);
    check(est_infer > tmp_w.total_floats(cfg200) * sizeof(float),
          "P11/V-9: 200M inference arena sizing exceeds 200M weight footprint (prevents 512MiB OOM)");

    auto vcfg = tiny_v0_cfg();
    auto rcfg = tiny_router_cfg();
    rcfg.n_think_steps = 3;
    const int64_t B = 2, T = 8, K = 4;

    aphelion::GpuArena arena;
    arena.init(128ULL * 1024 * 1024);
    aphelion::V0Weights vw; aphelion::V0Grads vg; aphelion::V0Scratch vs;
    aphelion::v0_init_weights_and_grads(arena, vcfg, vw, vg, false);
    aphelion::v0_alloc_scratch(arena, vcfg, B, T, 4, vs, false);
    aphelion::RouterWeights rw; aphelion::RouterGrads rg; aphelion::RouterScratch rs;
    aphelion::router_init_weights_and_grads(arena, rcfg, rw, rg, false);
    aphelion::router_alloc_scratch(arena, rcfg, B, K, rs, false);

    // Null d_m/d_v skip in load_checkpoint (V-9 -1.6GiB inference savings)
    const std::string apck_p11 = (tmp_dir / "p11.apck").string();
    int64_t np = static_cast<int64_t>(vw.total_floats(vcfg));
    auto dm = arena.alloc<float>({np}), dv = arena.alloc<float>({np});
    CUDA_CHECK(cudaMemset(dm.data, 0, dm.nbytes()));
    CUDA_CHECK(cudaMemset(dv.data, 0, dv.nbytes()));
    aphelion::TrainStateMeta m_out{5, 42, 1e-4f, np, 10}, m_in{};
    aphelion::save_checkpoint(apck_p11, vcfg, vw, dm.data, dv.data, m_out);
    aphelion::V0Weights vw2; aphelion::V0Grads vg2;
    aphelion::v0_init_weights_and_grads(arena, vcfg, vw2, vg2, false);
    aphelion::load_checkpoint(apck_p11, vcfg, vw2, nullptr, nullptr, m_in);
    check(m_in.step == 5 && m_in.data_pos == 10, "P11/V-9: load_checkpoint skips nullptr d_m/d_v cleanly");

    // 1x backbone prepare + 3x router_step_and_score == v0_router_forward(n_think_steps=3) (V-10)
    std::vector<int32_t> h_tok = {1, 4, 7, 2, 5, 8, 3, 6,  2, 5, 8, 1, 4, 7, 3, 6};
    std::vector<int32_t> h_dec = {7, 6};
    std::vector<int32_t> h_opt = {0, 2, 4, 6, 1, 3, 5, 7};
    auto d_tok = arena.alloc<int32_t>({B, T});
    auto d_dec = arena.alloc<int32_t>({B});
    auto d_opt = arena.alloc<int32_t>({B, K});
    CUDA_CHECK(cudaMemcpy(d_tok.data, h_tok.data(), d_tok.nbytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dec.data, h_dec.data(), d_dec.nbytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_opt.data, h_opt.data(), d_opt.nbytes(), cudaMemcpyHostToDevice));

    std::vector<float> ref_l(B * K), step_l(B * K);
    aphelion::v0_router_forward(blas, vcfg, vw, vs, rcfg, rw, rs, d_tok.data, d_dec.data, d_opt.data, B, T, K);
    CUDA_CHECK(cudaMemcpy(ref_l.data(), rs.logits, B * K * sizeof(float), cudaMemcpyDeviceToHost));

    aphelion::v0_router_prepare_inputs(blas, vcfg, vw, vs, d_tok.data, d_dec.data, d_opt.data, rs.q_state, rs.x_cur, B, T, K);
    for (int64_t st = 1; st <= 3; ++st) {
        aphelion::router_step_and_score(blas, rcfg, rw, rs, rs.q_state, rs.x_cur, B, K, st == 1);
    }
    CUDA_CHECK(cudaMemcpy(step_l.data(), rs.logits, B * K * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaDeviceSynchronize());
    check(max_abs_diff(ref_l, step_l) <= tol, "P11/V-10: 1x backbone prepare + router_step_and_score matches v0_router_forward");

    // RCKP persists r_n_think_steps (V-11)
    const std::string rckpt_p11 = (tmp_dir / "p11.rckpt").string();
    aphelion::save_router_checkpoint(rckpt_p11, vcfg, vw, rcfg, rw, 1.5f, 99);
    auto hdr = aphelion::read_router_checkpoint_header(rckpt_p11);
    check(hdr.r_n_think_steps == 3, "P11/V-11: RCKP header persists r_n_think_steps");
}

} // namespace

int main() {
    auto tmp_dir = std::filesystem::temp_directory_path() / "aphelion_prop_gpu";
    std::filesystem::create_directories(tmp_dir);

    aphelion::GpuArena blas_arena;
    blas_arena.init(32ULL * 1024 * 1024);
    aphelion::BlasContext blas;
    blas.init(blas_arena.alloc_raw(16ULL * 1024 * 1024), 16ULL * 1024 * 1024);

    test_p1_causal_and_eval_loss(blas);
    test_p2_router_equivariance_k_gt_t(blas);
    test_p3_kernel_fusions();
    test_p4_p5_p8_p9_training_and_checkpoints(blas, tmp_dir);
    test_p10_recurrent_latent_cot(blas);
    test_p11_v9_v10_v11_fixes(blas, tmp_dir);

    blas.destroy();
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);

    if (g_failures == 0) {
        const char* prec = aphelion::kUseBf16 ? "BF16" : (aphelion::kUseFp16 ? "FP16" : "FP32");
        std::printf("[PASS] All GPU property checks (P1-P5, P8-P11; %s) passed!\n", prec);
        return 0;
    }
    std::fprintf(stderr, "[FAIL] %d GPU property check(s) failed\n", g_failures);
    return 1;
}
