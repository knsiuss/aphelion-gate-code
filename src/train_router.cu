#include "aphelion/arena.hpp"
#include "aphelion/calibration.hpp"
#include "aphelion/checkpoint.hpp"
#include "aphelion/cuda_utils.hpp"
#include "aphelion/kernels.hpp"
#include "aphelion/model_v0.hpp"
#include "aphelion/router_checkpoint.hpp"
#include "aphelion/router_dataloader.hpp"
#include "aphelion/router_head.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct TrainRouterArgs {
    std::string train_path;
    std::string val_path;
    std::string init_backbone_path;
    std::string load_path;
    std::string save_path;
    int64_t batch_size = 4;
    int64_t steps = 200;
    int64_t log_every = 20;
    float lr = 1e-3f;
    float backbone_lr = 3e-4f;
    float weight_decay = 0.01f;
    uint64_t seed = 42;
    int64_t n_layers = 4;
    int64_t d_model = 256;
    int64_t d_ff = 688;
    int64_t n_q_heads = 4;
    int64_t n_kv_heads = 2;
    int64_t vocab_size = 1024;
    int64_t think_steps = 1;
};

TrainRouterArgs parse_args(int argc, char** argv) {
    TrainRouterArgs a;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string k = argv[i];
        std::string v = argv[i + 1];
        if (k == "--train") a.train_path = v;
        else if (k == "--val") a.val_path = v;
        else if (k == "--init-backbone") a.init_backbone_path = v;
        else if (k == "--load") a.load_path = v;
        else if (k == "--save") a.save_path = v;
        else if (k == "--batch") a.batch_size = std::stoll(v);
        else if (k == "--steps") a.steps = std::stoll(v);
        else if (k == "--log-every") a.log_every = std::stoll(v);
        else if (k == "--lr") a.lr = std::stof(v);
        else if (k == "--backbone-lr") a.backbone_lr = std::stof(v);
        else if (k == "--wd") a.weight_decay = std::stof(v);
        else if (k == "--seed") a.seed = std::stoull(v);
        else if (k == "--layers") a.n_layers = std::stoll(v);
        else if (k == "--d-model") a.d_model = std::stoll(v);
        else if (k == "--d-ff") a.d_ff = std::stoll(v);
        else if (k == "--vocab") a.vocab_size = std::stoll(v);
        else if (k == "--think-steps") a.think_steps = std::max<int64_t>(1, std::stoll(v));
    }
    return a;
}

// The gather/scatter kernels index positions raw, so a bad shard corrupts GPU
// memory instead of failing. Check on the host before anything is launched.
void validate_batch(const std::vector<int32_t>& decide_pos,
                    const std::vector<int32_t>& opt_pos,
                    const std::vector<int32_t>& targets,
                    int64_t B, int64_t K, int64_t T) {
    for (int64_t b = 0; b < B; ++b) {
        if (decide_pos[b] < 0 || decide_pos[b] >= T) {
            throw std::runtime_error("router batch: decide_pos " +
                                     std::to_string(decide_pos[b]) + " outside [0," +
                                     std::to_string(T) + ") at row " + std::to_string(b));
        }
        if (targets[b] < 0 || targets[b] >= K) {
            throw std::runtime_error("router batch: target " +
                                     std::to_string(targets[b]) + " outside [0," +
                                     std::to_string(K) + ") at row " + std::to_string(b));
        }
        for (int64_t k = 0; k < K; ++k) {
            int32_t pos = opt_pos[b * K + k];
            if (pos < 0 || pos >= T) {
                throw std::runtime_error("router batch: opt_pos " + std::to_string(pos) +
                                         " outside [0," + std::to_string(T) + ") at row " +
                                         std::to_string(b) + " option " + std::to_string(k));
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    auto args = parse_args(argc, argv);
    if (args.train_path.empty()) {
        std::fprintf(stderr, "Usage: aphelion_train_router --train <train.rbin> [--val <val.rbin>] [--steps 200] [--batch 4]\n");
        return EXIT_FAILURE;
    }

    aphelion::RouterDataLoader train_dl;
    train_dl.open(args.train_path, args.seed, true, static_cast<uint32_t>(args.vocab_size));
    const int64_t T = train_dl.seq_len();
    const int64_t K = train_dl.n_options();
    const int64_t B = args.batch_size;

    aphelion::V0Config vcfg{};
    vcfg.n_layers = args.n_layers;
    vcfg.d_model = args.d_model;
    vcfg.d_ff = args.d_ff;
    vcfg.n_q_heads = args.n_q_heads;
    vcfg.n_kv_heads = args.n_kv_heads;
    vcfg.d_head = args.d_model / args.n_q_heads;
    vcfg.vocab_size = args.vocab_size;

    aphelion::RouterConfig rcfg{};
    rcfg.n_layers = 2;
    rcfg.d_model = args.d_model;
    rcfg.d_ff = args.d_ff;
    rcfg.n_heads = args.n_q_heads;
    rcfg.n_think_steps = args.think_steps;

    aphelion::GpuArena arena;
    arena.init(aphelion::estimate_v0_arena_bytes(vcfg, B, T, 8, true, true) +
               aphelion::estimate_router_arena_bytes(rcfg, B, K, true));
    aphelion::BlasContext blas;
    blas.init(arena.alloc_raw(16ULL * 1024 * 1024), 16ULL * 1024 * 1024);

    aphelion::V0Weights vw;
    aphelion::V0Grads vg;
    aphelion::v0_init_weights_and_grads(arena, vcfg, vw, vg);
    aphelion::V0Scratch vs;
    aphelion::v0_alloc_scratch(arena, vcfg, B, T, 8, vs);

    aphelion::RouterWeights rw;
    aphelion::RouterGrads rg;
    aphelion::router_init_weights_and_grads(arena, rcfg, rw, rg);
    aphelion::RouterScratch rs;
    aphelion::router_alloc_scratch(arena, rcfg, B, K, rs);

    float cal_temperature = 1.0f;
    uint64_t ckpt_step = 0;
    if (!args.load_path.empty()) {
        aphelion::load_router_checkpoint(args.load_path, vcfg, vw, rcfg, rw, cal_temperature, ckpt_step);
        std::printf("[RouterSFT] Loaded checkpoint %s (step=%llu, T=%.3f)\n",
                    args.load_path.c_str(), static_cast<unsigned long long>(ckpt_step), cal_temperature);
    }

    int64_t v_n = static_cast<int64_t>(vw.total_floats(vcfg));
    int64_t r_n = static_cast<int64_t>(rw.total_floats(rcfg));
    float* vm = arena.alloc<float>({v_n}).data;
    float* vv = arena.alloc<float>({v_n}).data;
    float* rm = arena.alloc<float>({r_n}).data;
    float* rv = arena.alloc<float>({r_n}).data;
    CUDA_CHECK(cudaMemset(vm, 0, static_cast<size_t>(v_n) * sizeof(float)));
    CUDA_CHECK(cudaMemset(vv, 0, static_cast<size_t>(v_n) * sizeof(float)));
    CUDA_CHECK(cudaMemset(rm, 0, static_cast<size_t>(r_n) * sizeof(float)));
    CUDA_CHECK(cudaMemset(rv, 0, static_cast<size_t>(r_n) * sizeof(float)));

    if (!args.init_backbone_path.empty()) {
        aphelion::TrainStateMeta bb_meta{};
        aphelion::load_checkpoint(args.init_backbone_path, vcfg, vw, vm, vv, bb_meta);
        CUDA_CHECK(cudaMemset(vm, 0, static_cast<size_t>(v_n) * sizeof(float)));
        CUDA_CHECK(cudaMemset(vv, 0, static_cast<size_t>(v_n) * sizeof(float)));
        aphelion::v0_sync_compute_weights(vcfg, vw);
        std::printf("[RouterSFT] Warm-started backbone from %s\n", args.init_backbone_path.c_str());
    }

    auto d_tok = arena.alloc<int32_t>({B, T});
    auto d_dec = arena.alloc<int32_t>({B});
    auto d_opt = arena.alloc<int32_t>({B, K});
    auto d_tgt = arena.alloc<int32_t>({B});

    std::vector<int32_t> h_tok(B * T), h_dec(B), h_opt(B * K), h_tgt(B);

    std::printf("[RouterSFT] train=%s (N=%llu, T=%lld, K=%lld) | B=%lld steps=%lld | low_prec=%d\n",
                args.train_path.c_str(), static_cast<unsigned long long>(train_dl.n_samples()),
                static_cast<long long>(T), static_cast<long long>(K),
                static_cast<long long>(B), static_cast<long long>(args.steps),
                aphelion::kUseLowPrec ? 1 : 0);
    std::fflush(stdout);

    for (int64_t step = 1; step <= args.steps; ++step) {
        train_dl.next_batch(B, h_tok.data(), h_dec.data(), h_opt.data(), h_tgt.data());
        validate_batch(h_dec, h_opt, h_tgt, B, K, T);
        CUDA_CHECK(cudaMemcpy(d_tok.data, h_tok.data(), d_tok.nbytes(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dec.data, h_dec.data(), d_dec.nbytes(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_opt.data, h_opt.data(), d_opt.nbytes(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tgt.data, h_tgt.data(), d_tgt.nbytes(), cudaMemcpyHostToDevice));

        float loss = 0.0f;
        aphelion::v0_router_forward_backward(
            blas, vcfg, vw, vg, vs, rcfg, rw, rg, rs,
            d_tok.data, d_dec.data, d_opt.data, d_tgt.data,
            B, T, K, &loss);
        CUDA_CHECK(cudaDeviceSynchronize());

        float *mp = vm, *vp = vv;
        aphelion::for_each_v0_param(vcfg, vw, vg, [&](float* p, float* gr, int64_t n, float) {
            aphelion::adamw_step(p, mp, vp, gr, n, args.backbone_lr, 0.9f, 0.999f, 1e-8f, args.weight_decay, static_cast<int>(step));
            mp += n; vp += n;
        });
        mp = rm; vp = rv;
        aphelion::for_each_router_param(rcfg, rw, rg, [&](float* p, float* gr, int64_t n) {
            aphelion::adamw_step(p, mp, vp, gr, n, args.lr, 0.9f, 0.999f, 1e-8f, args.weight_decay, static_cast<int>(step));
            mp += n; vp += n;
        });

        aphelion::v0_sync_compute_weights(vcfg, vw);
        aphelion::router_sync_compute_weights(rcfg, rw, rw.cw);

        if (step == 1 || step % args.log_every == 0 || step == args.steps) {
            std::printf("step %4lld/%lld | train_loss=%.4f\n",
                        static_cast<long long>(step), static_cast<long long>(args.steps), loss);
            std::fflush(stdout);
        }
    }

    if (!args.val_path.empty()) {
        aphelion::RouterDataLoader val_dl;
        val_dl.open(args.val_path, args.seed, false, static_cast<uint32_t>(vcfg.vocab_size));
        int64_t val_n = static_cast<int64_t>(val_dl.n_samples());
        int64_t n_batches = (val_n + B - 1) / B;

        std::vector<float> all_logits;
        std::vector<int32_t> all_targets;
        all_logits.reserve(static_cast<size_t>(val_n * K));
        all_targets.reserve(static_cast<size_t>(val_n));
        std::vector<float> batch_logits(static_cast<size_t>(B * K));

        for (int64_t bi = 0; bi < n_batches; ++bi) {
            val_dl.next_batch(B, h_tok.data(), h_dec.data(), h_opt.data(), h_tgt.data());
            CUDA_CHECK(cudaMemcpy(d_tok.data, h_tok.data(), d_tok.nbytes(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_dec.data, h_dec.data(), d_dec.nbytes(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_opt.data, h_opt.data(), d_opt.nbytes(), cudaMemcpyHostToDevice));

            aphelion::v0_router_forward(
                blas, vcfg, vw, vs, rcfg, rw, rs,
                d_tok.data, d_dec.data, d_opt.data,
                B, T, K);
            CUDA_CHECK(cudaMemcpy(batch_logits.data(), rs.logits, static_cast<size_t>(B * K) * sizeof(float), cudaMemcpyDeviceToHost));

            int64_t take = std::min(B, val_n - bi * B);
            for (int64_t i = 0; i < take; ++i) {
                all_targets.push_back(h_tgt[i]);
                for (int64_t k = 0; k < K; ++k) all_logits.push_back(batch_logits[static_cast<size_t>(i * K + k)]);
            }
        }

        auto raw = aphelion::eval_calibration(all_logits.data(), all_targets.data(), val_n, K, 1.0f);
        float T_opt = aphelion::fit_temperature(all_logits.data(), all_targets.data(), val_n, K);
        cal_temperature = T_opt;
        auto cal = aphelion::eval_calibration(all_logits.data(), all_targets.data(), val_n, K, T_opt);

        std::printf("\n[Val Raw] T=1.000 | Acc=%.2f%% | NLL=%.4f | Brier=%.4f | ECE=%.4f\n",
                    raw.accuracy * 100.0f, raw.nll, raw.brier_score, raw.ece);
        std::printf("[Val Cal] T=%.3f | Acc=%.2f%% | NLL=%.4f | Brier=%.4f | ECE=%.4f\n",
                    cal.temperature, cal.accuracy * 100.0f, cal.nll, cal.brier_score, cal.ece);
    }

    if (!args.save_path.empty()) {
        aphelion::save_router_checkpoint(args.save_path, vcfg, vw, rcfg, rw, cal_temperature,
                                         ckpt_step + static_cast<uint64_t>(args.steps));
        std::printf("[RouterSFT] Saved checkpoint %s (T=%.3f)\n", args.save_path.c_str(), cal_temperature);
    }

    blas.destroy();
    return EXIT_SUCCESS;
}