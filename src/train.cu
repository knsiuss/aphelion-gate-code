#include "aphelion/arena.hpp"
#include "aphelion/checkpoint.hpp"
#include "aphelion/cuda_utils.hpp"
#include "aphelion/dataloader.hpp"
#include "aphelion/kernels.hpp"
#include "aphelion/model_v0.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#ifdef APHELION_NCCL
#include <nccl.h>
#include <thread>
#define NCCL_CHECK(expr)                                                        \
    do {                                                                        \
        ncclResult_t res__ = (expr);                                            \
        if (res__ != ncclSuccess) {                                             \
            std::fprintf(stderr, "[NCCL ERROR] %s:%d: %s\n", __FILE__,          \
                         __LINE__, ncclGetErrorString(res__));                  \
            std::exit(EXIT_FAILURE);                                            \
        }                                                                       \
    } while (0)
#endif

namespace {

struct CliArgs {
    std::string shard_path;
    std::string val_shard_path;
    std::string ckpt_in;
    std::string ckpt_out;
    std::string arch = "15m";
    int steps = 150;
    int warmup_steps = 10;
    int decay_steps = 20;
    int grad_accum = 1;
    int eval_every = 50;
    int eval_steps = 10;
    float lr = 1e-3f;
    float max_grad_norm = 1.0f;
    int64_t batch_size = 4;
    int64_t seq_len = 128;
    int64_t chunk_rows = 128;
    int gpus = 1;
};

CliArgs parse_args(int argc, char** argv) {
    CliArgs a;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--shard") == 0 && i + 1 < argc) a.shard_path = argv[++i];
        else if (std::strcmp(argv[i], "--val-shard") == 0 && i + 1 < argc) a.val_shard_path = argv[++i];
        else if (std::strcmp(argv[i], "--ckpt-in") == 0 && i + 1 < argc) a.ckpt_in = argv[++i];
        else if (std::strcmp(argv[i], "--ckpt-out") == 0 && i + 1 < argc) a.ckpt_out = argv[++i];
        else if (std::strcmp(argv[i], "--steps") == 0 && i + 1 < argc) a.steps = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) a.warmup_steps = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--decay") == 0 && i + 1 < argc) a.decay_steps = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--grad-accum") == 0 && i + 1 < argc) a.grad_accum = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--eval-every") == 0 && i + 1 < argc) a.eval_every = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--eval-steps") == 0 && i + 1 < argc) a.eval_steps = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--lr") == 0 && i + 1 < argc) a.lr = std::strtof(argv[++i], nullptr);
        else if (std::strcmp(argv[i], "--clip") == 0 && i + 1 < argc) a.max_grad_norm = std::strtof(argv[++i], nullptr);
        else if (std::strcmp(argv[i], "--B") == 0 && i + 1 < argc) a.batch_size = std::atoll(argv[++i]);
        else if (std::strcmp(argv[i], "--T") == 0 && i + 1 < argc) a.seq_len = std::atoll(argv[++i]);
        else if (std::strcmp(argv[i], "--chunk-rows") == 0 && i + 1 < argc) a.chunk_rows = std::atoll(argv[++i]);
        else if (std::strcmp(argv[i], "--arch") == 0 && i + 1 < argc) a.arch = argv[++i];
        else if (std::strcmp(argv[i], "--gpus") == 0 && i + 1 < argc) a.gpus = std::atoi(argv[++i]);
    }
    if (a.grad_accum < 1) a.grad_accum = 1;
    if (a.chunk_rows < 1) a.chunk_rows = 128;
    if (a.gpus < 1) a.gpus = 1;
    return a;
}

float wsd_lr(int step, int total_steps, int warmup, int decay, float max_lr) {
    if (warmup > 0 && step <= warmup) return max_lr * (static_cast<float>(step) / static_cast<float>(warmup));
    int decay_start = total_steps - decay;
    if (decay > 0 && step > decay_start) {
        float rem = static_cast<float>(total_steps - step);
        return max_lr * (rem > 0.0f ? rem / static_cast<float>(decay) : 0.0f);
    }
    return max_lr;
}

class ThreadBarrier {
public:
    explicit ThreadBarrier(int count) : count_(count), waiting_(0), epoch_(0) {}
    void arrive_and_wait() {
        std::unique_lock<std::mutex> lock(mu_);
        int ep = epoch_;
        if (++waiting_ == count_) {
            waiting_ = 0;
            ++epoch_;
            cv_.notify_all();
        } else {
            cv_.wait(lock, [&] { return ep != epoch_; });
        }
    }
private:
    int count_;
    int waiting_;
    int epoch_;
    std::mutex mu_;
    std::condition_variable cv_;
};

size_t estimate_v0_arena_bytes(const aphelion::V0Config& cfg, int64_t B, int64_t T, int64_t chunk_rows) {
    aphelion::V0Weights tmp{};
    const size_t n_params = tmp.total_floats(cfg);
    const size_t weight_bytes = n_params * (4ULL * sizeof(float) +
        (aphelion::kUseLowPrec ? sizeof(aphelion::scalar_t) : 0ULL));
    const int64_t L = cfg.n_layers, D = cfg.d_model, D_ff = cfg.d_ff;
    const int64_t q_dim = cfg.n_q_heads * cfg.d_head, kv_dim = cfg.n_kv_heads * cfg.d_head;
    const size_t bt = static_cast<size_t>(B * T);
    const size_t saved_per_layer =
        bt * static_cast<size_t>(5 * D + 2 * q_dim + 2 * kv_dim + 2 * D_ff) * sizeof(aphelion::scalar_t)
        + bt * static_cast<size_t>(cfg.n_q_heads) * sizeof(float) * 2ULL
        + bt * static_cast<size_t>(D) * sizeof(float);
    const size_t ce_bytes = static_cast<size_t>(chunk_rows) * static_cast<size_t>(cfg.vocab_size)
        * (sizeof(aphelion::scalar_t) + sizeof(float)) * 2ULL;
    const size_t act_bytes = static_cast<size_t>(L) * saved_per_layer
        + bt * static_cast<size_t>(D) * sizeof(float) * 8ULL
        + ce_bytes;
    return aphelion::align_up(weight_bytes + act_bytes + 256ULL * 1024 * 1024);
}

float clip_global_grad_norm(const aphelion::V0Config& cfg, aphelion::V0Weights& w,
                            aphelion::V0Grads& g, float* d_norm_sq, float max_norm,
                            cudaStream_t stream) {
    CUDA_CHECK(cudaMemsetAsync(d_norm_sq, 0, sizeof(float), stream));
    aphelion::for_each_v0_param(cfg, w, g, [&](float*, float* gr, int64_t n, float) {
        aphelion::grad_norm_sq_accum(d_norm_sq, gr, n, stream);
    });
    float h_norm_sq = 0.0f;
    CUDA_CHECK(cudaMemcpyAsync(&h_norm_sq, d_norm_sq, sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (!std::isfinite(h_norm_sq)) return h_norm_sq;
    float gnorm = std::sqrt(h_norm_sq);
    if (max_norm > 0.0f && gnorm > max_norm) {
        float scale = max_norm / (gnorm + 1e-6f);
        aphelion::for_each_v0_param(cfg, w, g, [&](float*, float* gr, int64_t n, float) {
            aphelion::grad_scale(gr, n, scale, stream);
        });
    }
    return gnorm;
}

float eval_val_loss(const aphelion::BlasContext& blas, const aphelion::V0Config& cfg,
                    const aphelion::V0Weights& w, aphelion::V0Scratch& s,
                    aphelion::BinaryShardLoader& val_loader,
                    int32_t* d_in, int32_t* d_tgt, std::vector<int32_t>& h_in,
                    std::vector<int32_t>& h_tgt, int64_t B, int64_t T,
                    int64_t chunk_rows, int eval_steps, cudaStream_t stream) {
    val_loader.seek(0);
    double sum = 0.0;
    size_t nbytes = static_cast<size_t>(B * T) * sizeof(int32_t);
    for (int i = 0; i < eval_steps; ++i) {
        val_loader.next_batch(h_in.data(), h_tgt.data(), B, T);
        CUDA_CHECK(cudaMemcpyAsync(d_in, h_in.data(), nbytes, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_tgt, h_tgt.data(), nbytes, cudaMemcpyHostToDevice, stream));
        float loss = 0.0f;
        aphelion::v0_forward_loss(blas, cfg, w, s, d_in, d_tgt, B, T, chunk_rows, &loss, stream);
        sum += static_cast<double>(loss);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return static_cast<float>(sum / static_cast<double>(eval_steps));
}

} // namespace

int run_worker(int rank, int world_size, const CliArgs& args, void* nccl_comm_ptr,
               ThreadBarrier* sync_barrier) {
    if (world_size > 1) CUDA_CHECK(cudaSetDevice(rank));
    bool is_main = (rank == 0);

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    aphelion::V0Config cfg = (args.arch == "200m")
        ? aphelion::V0Config::gatecore_200m()
        : aphelion::V0Config::proxy_15m();

    const int64_t B = args.batch_size, T = args.seq_len, bt = B * T;
    const int64_t chunk_rows = (args.chunk_rows > bt) ? bt : args.chunk_rows;

    aphelion::GpuArena arena;
    arena.init(estimate_v0_arena_bytes(cfg, B, T, chunk_rows));

    size_t ws_bytes = 16ULL * 1024 * 1024;
    aphelion::BlasContext blas;
    blas.init(arena.alloc_raw(ws_bytes), ws_bytes);

    aphelion::V0Weights weights;
    aphelion::V0Grads grads;
    aphelion::v0_init_weights_and_grads(arena, cfg, weights, grads);

    int64_t n_params = static_cast<int64_t>(weights.total_floats(cfg));
    if (is_main) {
        const char* prec_name = aphelion::kUseBf16 ? "bf16" : (aphelion::kUseFp16 ? "fp16" : "fp32");
        std::printf("[ARCH] %s | %.2fM params | L=%lld D=%lld D_ff=%lld H=%lld/%lld | prec=%s | gpus=%d\n",
                    args.arch.c_str(), static_cast<double>(n_params) / 1e6,
                    static_cast<long long>(cfg.n_layers), static_cast<long long>(cfg.d_model),
                    static_cast<long long>(cfg.d_ff), static_cast<long long>(cfg.n_q_heads),
                    static_cast<long long>(cfg.n_kv_heads), prec_name, world_size);
        std::fflush(stdout);
    }
    float* d_m = arena.alloc<float>({n_params}).data;
    float* d_v = arena.alloc<float>({n_params}).data;
    CUDA_CHECK(cudaMemsetAsync(d_m, 0, static_cast<size_t>(n_params) * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(d_v, 0, static_cast<size_t>(n_params) * sizeof(float), stream));
    float* d_norm_sq = arena.alloc<float>({1}).data;
    auto d_in = arena.alloc<int32_t>({bt});
    auto d_tgt = arena.alloc<int32_t>({bt});

    aphelion::V0Scratch scratch;
    aphelion::v0_alloc_scratch(arena, cfg, B, T, chunk_rows, scratch, /*training=*/true);

    aphelion::BinaryShardLoader loader, val_loader;
    bool use_shard = !args.shard_path.empty();
    bool use_val = !args.val_shard_path.empty();
    const uint32_t max_vocab = static_cast<uint32_t>(cfg.vocab_size);
    if (use_shard) loader.open(args.shard_path, max_vocab);
    if (use_val) val_loader.open(args.val_shard_path, max_vocab);

    aphelion::TrainStateMeta meta{0, 42, args.lr, n_params, 0};
    if (!args.ckpt_in.empty()) {
        aphelion::load_checkpoint(args.ckpt_in, cfg, weights, d_m, d_v, meta);
        if (use_shard) loader.seek(meta.data_pos);
        if (is_main) {
            std::printf("[RESUME] step=%d data_pos=%llu max_lr=%.2e\n",
                        meta.step, static_cast<unsigned long long>(meta.data_pos), meta.lr);
            std::fflush(stdout);
        }
    }

    std::vector<int32_t> h_in(bt), h_tgt(bt);
    if (!use_shard) {
        for (int64_t i = 0; i < bt; ++i) {
            h_in[i] = static_cast<int32_t>((i * 37 + 11) % cfg.vocab_size);
            h_tgt[i] = static_cast<int32_t>(((i + 1) * 37 + 11) % cfg.vocab_size);
        }
        CUDA_CHECK(cudaMemcpyAsync(d_in.data, h_in.data(), d_in.nbytes(), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_tgt.data, h_tgt.data(), d_tgt.nbytes(), cudaMemcpyHostToDevice, stream));
    }

    int start_step = meta.step + 1;
    int end_step = meta.step + args.steps;
    auto t0 = std::chrono::steady_clock::now();

#ifdef APHELION_FP16
    float loss_scale = 65536.0f;
    int fp16_good_steps = 0;
    constexpr int kFp16GrowthInterval = 200;
#else
    constexpr float loss_scale = 1.0f;
#endif

    for (int s = start_step; s <= end_step; ++s) {
        double loss_sum = 0.0;
        for (int m = 0; m < args.grad_accum; ++m) {
            if (use_shard) {
                for (int r = 0; r < world_size; ++r) {
                    if (r == rank) {
                        loader.next_batch(h_in.data(), h_tgt.data(), B, T);
                    } else {
                        loader.skip(static_cast<uint64_t>(bt));
                    }
                }
                CUDA_CHECK(cudaMemcpyAsync(d_in.data, h_in.data(), d_in.nbytes(), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_tgt.data, h_tgt.data(), d_tgt.nbytes(), cudaMemcpyHostToDevice, stream));
            }
            float micro_loss = 0.0f;
            aphelion::v0_forward_backward(blas, cfg, weights, grads, scratch,
                                          d_in.data, d_tgt.data, B, T, chunk_rows,
                                          &micro_loss, stream, m > 0, loss_scale);
            loss_sum += static_cast<double>(micro_loss);
        }

#ifdef APHELION_NCCL
        if (world_size > 1) {
            ncclComm_t comm = static_cast<ncclComm_t>(nccl_comm_ptr);
            NCCL_CHECK(ncclGroupStart());
            aphelion::for_each_v0_param(cfg, weights, grads, [&](float*, float* gr, int64_t n, float) {
                NCCL_CHECK(ncclAllReduce(gr, gr, static_cast<size_t>(n), ncclFloat, ncclSum, comm, stream));
            });
            NCCL_CHECK(ncclGroupEnd());
        }
#else
        (void)nccl_comm_ptr;
#endif

        int total_accum = args.grad_accum * world_size;
        float inv_grad_scale = 1.0f / (loss_scale * static_cast<float>(total_accum));
        if (total_accum > 1 || loss_scale != 1.0f) {
            aphelion::for_each_v0_param(cfg, weights, grads, [&](float*, float* gr, int64_t n, float) {
                aphelion::grad_scale(gr, n, inv_grad_scale, stream);
            });
        }

        float loss = static_cast<float>(loss_sum / static_cast<double>(args.grad_accum));
        float gnorm = clip_global_grad_norm(cfg, weights, grads, d_norm_sq, args.max_grad_norm, stream);
        float cur_lr = wsd_lr(s, end_step, args.warmup_steps, args.decay_steps, meta.lr);

        if (!std::isfinite(gnorm) || !std::isfinite(loss)) {
#ifdef APHELION_FP16
            loss_scale = std::max(1.0f, loss_scale * 0.5f);
            fp16_good_steps = 0;
            if (is_main) {
                std::printf("[FP16 OVERFLOW step %4d] skipping update; new loss_scale=%.0f\n", s, loss_scale);
                std::fflush(stdout);
            }
#else
            if (is_main) {
                std::fprintf(stderr, "[WARN step %4d] non-finite grad/loss detected; skipping update\n", s);
                std::fflush(stderr);
            }
#endif
        } else {
            float* m_ptr = d_m;
            float* v_ptr = d_v;
            aphelion::for_each_v0_param(cfg, weights, grads, [&](float* p, float* gr, int64_t n, float wd) {
                aphelion::adamw_step(p, m_ptr, v_ptr, gr, n, cur_lr, 0.9f, 0.999f, 1e-8f, wd, s, stream);
                m_ptr += n;
                v_ptr += n;
            });
            aphelion::v0_sync_compute_weights(cfg, weights, stream);
#ifdef APHELION_FP16
            if (++fp16_good_steps >= kFp16GrowthInterval) {
                loss_scale = std::min(65536.0f, loss_scale * 2.0f);
                fp16_good_steps = 0;
            }
#endif
        }

        meta.step = s;
        if (use_shard) meta.data_pos = loader.position();

        if (is_main && (s == start_step || s % 10 == 0 || s == end_step)) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            double tok_s = static_cast<double>(s - start_step + 1) * bt * args.grad_accum * world_size / (sec > 1e-6 ? sec : 1e-6);
            std::printf("[step %4d/%4d] loss=%.4f gnorm=%.2f lr=%.2e tok/s=%.0f arena=%zu MiB\n",
                        s, end_step, loss, gnorm, cur_lr, tok_s, arena.used_bytes() / (1024 * 1024));
            std::fflush(stdout);
        }

        if (use_val && args.eval_every > 0 && (s % args.eval_every == 0 || s == end_step)) {
            if (sync_barrier) sync_barrier->arrive_and_wait();
            if (is_main) {
                float val_loss = eval_val_loss(blas, cfg, weights, scratch, val_loader,
                                               d_in.data, d_tgt.data, h_in, h_tgt,
                                               B, T, chunk_rows, args.eval_steps, stream);
                std::printf("[EVAL step %4d] val_loss=%.4f\n", s, val_loss);
                std::fflush(stdout);
            }
            if (sync_barrier) sync_barrier->arrive_and_wait();
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (sync_barrier) sync_barrier->arrive_and_wait();
    if (is_main && !args.ckpt_out.empty()) {
        aphelion::save_checkpoint(args.ckpt_out, cfg, weights, d_m, d_v, meta);
        std::printf("[CKPT] Saved step=%d pos=%llu to %s\n",
                    meta.step, static_cast<unsigned long long>(meta.data_pos), args.ckpt_out.c_str());
        std::fflush(stdout);
    }
    if (sync_barrier) sync_barrier->arrive_and_wait();

    CUDA_CHECK(cudaStreamDestroy(stream));
    blas.destroy();
    return EXIT_SUCCESS;
}

int main(int argc, char** argv) {
    CliArgs args = parse_args(argc, argv);
    if (args.gpus <= 1) {
        return run_worker(0, 1, args, nullptr, nullptr);
    }
#ifdef APHELION_NCCL
    std::vector<ncclComm_t> comms(static_cast<size_t>(args.gpus));
    std::vector<int> devs(static_cast<size_t>(args.gpus));
    for (int i = 0; i < args.gpus; ++i) devs[static_cast<size_t>(i)] = i;
    NCCL_CHECK(ncclCommInitAll(comms.data(), args.gpus, devs.data()));

    ThreadBarrier sync_barrier(args.gpus);
    std::vector<std::thread> threads;
    for (int r = 0; r < args.gpus; ++r) {
        threads.emplace_back([&, r]() {
            run_worker(r, args.gpus, args, comms[static_cast<size_t>(r)], &sync_barrier);
        });
    }
    for (auto& t : threads) t.join();
    for (int i = 0; i < args.gpus; ++i) ncclCommDestroy(comms[static_cast<size_t>(i)]);
    return EXIT_SUCCESS;
#else
    std::fprintf(stderr, "[ERROR] --gpus > 1 requires building with -DAPHELION_USE_NCCL=ON\n");
    return EXIT_FAILURE;
#endif
}