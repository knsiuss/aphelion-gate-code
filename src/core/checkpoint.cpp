#include "aphelion/checkpoint.hpp"
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace aphelion {
namespace {

constexpr int32_t kCkptMagic = 0x4150434B; // "APCK"

void write_all(FILE* f, const void* src, size_t bytes) {
    if (std::fwrite(src, 1, bytes, f) != bytes) {
        std::fprintf(stderr, "[CKPT ERROR] Failed writing checkpoint bytes\n");
        std::exit(EXIT_FAILURE);
    }
}

void read_all(FILE* f, void* dst, size_t bytes) {
    if (std::fread(dst, 1, bytes, f) != bytes) {
        std::fprintf(stderr, "[CKPT ERROR] Failed reading checkpoint bytes\n");
        std::exit(EXIT_FAILURE);
    }
}

void write_d2f(FILE* f, const float* d_ptr, int64_t numel, cudaStream_t stream) {
    std::vector<float> host(static_cast<size_t>(numel));
    CUDA_CHECK(cudaMemcpyAsync(host.data(), d_ptr, host.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    write_all(f, host.data(), host.size() * sizeof(float));
}

void read_f2d(FILE* f, float* d_ptr, int64_t numel, cudaStream_t stream) {
    std::vector<float> host(static_cast<size_t>(numel));
    read_all(f, host.data(), host.size() * sizeof(float));
    CUDA_CHECK(cudaMemcpyAsync(d_ptr, host.data(), host.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

} // namespace

void save_checkpoint(const std::string& path, const V0Config& cfg,
                     const V0Weights& w, const float* d_m, const float* d_v,
                     const TrainStateMeta& meta, cudaStream_t stream) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        std::fprintf(stderr, "[CKPT ERROR] Cannot open %s for writing\n", path.c_str());
        std::exit(EXIT_FAILURE);
    }

    int64_t L = cfg.n_layers, D = cfg.d_model, D_ff = cfg.d_ff;
    int64_t q_dim = cfg.n_q_heads * cfg.d_head;
    int64_t kv_dim = cfg.n_kv_heads * cfg.d_head;
    int64_t vd = cfg.vocab_size * D;

    write_all(f, &kCkptMagic, sizeof(kCkptMagic));
    write_all(f, &meta, sizeof(meta));

    write_d2f(f, w.tok_emb, vd, stream);
    write_d2f(f, w.final_norm, D, stream);
    write_d2f(f, w.attn_norm, L * D, stream);
    write_d2f(f, w.wq, L * q_dim * D, stream);
    write_d2f(f, w.wk, L * kv_dim * D, stream);
    write_d2f(f, w.wv, L * kv_dim * D, stream);
    write_d2f(f, w.wo, L * D * q_dim, stream);
    write_d2f(f, w.q_norm, L * cfg.d_head, stream);
    write_d2f(f, w.k_norm, L * cfg.d_head, stream);
    write_d2f(f, w.ffn_norm, L * D, stream);
    write_d2f(f, w.w_gate, L * D_ff * D, stream);
    write_d2f(f, w.w_up, L * D_ff * D, stream);
    write_d2f(f, w.w_down, L * D * D_ff, stream);

    write_d2f(f, d_m, meta.n_params, stream);
    write_d2f(f, d_v, meta.n_params, stream);

    std::fclose(f);
}

void load_checkpoint(const std::string& path, const V0Config& cfg,
                     V0Weights& w, float* d_m, float* d_v,
                     TrainStateMeta& meta, cudaStream_t stream) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        std::fprintf(stderr, "[CKPT ERROR] Cannot open %s for reading\n", path.c_str());
        std::exit(EXIT_FAILURE);
    }

    int32_t magic = 0;
    read_all(f, &magic, sizeof(magic));
    if (magic != kCkptMagic) {
        std::fprintf(stderr, "[CKPT ERROR] Bad checkpoint magic: 0x%x\n", magic);
        std::exit(EXIT_FAILURE);
    }

    TrainStateMeta file_meta{};
    read_all(f, &file_meta, sizeof(file_meta));
    meta = file_meta;

    int64_t L = cfg.n_layers, D = cfg.d_model, D_ff = cfg.d_ff;
    int64_t q_dim = cfg.n_q_heads * cfg.d_head;
    int64_t kv_dim = cfg.n_kv_heads * cfg.d_head;
    int64_t vd = cfg.vocab_size * D;

    read_f2d(f, w.tok_emb, vd, stream);
    read_f2d(f, w.final_norm, D, stream);
    read_f2d(f, w.attn_norm, L * D, stream);
    read_f2d(f, w.wq, L * q_dim * D, stream);
    read_f2d(f, w.wk, L * kv_dim * D, stream);
    read_f2d(f, w.wv, L * kv_dim * D, stream);
    read_f2d(f, w.wo, L * D * q_dim, stream);
    read_f2d(f, w.q_norm, L * cfg.d_head, stream);
    read_f2d(f, w.k_norm, L * cfg.d_head, stream);
    read_f2d(f, w.ffn_norm, L * D, stream);
    read_f2d(f, w.w_gate, L * D_ff * D, stream);
    read_f2d(f, w.w_up, L * D_ff * D, stream);
    read_f2d(f, w.w_down, L * D * D_ff, stream);

    read_f2d(f, d_m, meta.n_params, stream);
    read_f2d(f, d_v, meta.n_params, stream);

    std::fclose(f);
}

} // namespace aphelion