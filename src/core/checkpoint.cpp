#include "aphelion/checkpoint.hpp"
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace aphelion {
namespace {

constexpr int32_t kCkptMagic = 0x4150434B; // "APCK"

void write_all(FILE* f, const void* src, size_t bytes) {
    if (std::fwrite(src, 1, bytes, f) != bytes) {
        throw std::runtime_error("[CKPT ERROR] Failed writing checkpoint bytes");
    }
}

void read_all(FILE* f, void* dst, size_t bytes) {
    if (std::fread(dst, 1, bytes, f) != bytes) {
        throw std::runtime_error("[CKPT ERROR] Failed reading checkpoint bytes");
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
    if (!f) throw std::runtime_error("[CKPT ERROR] Cannot open " + path + " for writing");

    TrainStateMeta out_meta = meta;
    out_meta.n_params = static_cast<int64_t>(w.total_floats(cfg));

    write_all(f, &kCkptMagic, sizeof(kCkptMagic));
    write_all(f, &out_meta, sizeof(out_meta));

    for_each_v0_weight(cfg, w, [&](const float* p, int64_t n, float) {
        write_d2f(f, p, n, stream);
    });
    write_d2f(f, d_m, out_meta.n_params, stream);
    write_d2f(f, d_v, out_meta.n_params, stream);

    std::fclose(f);
}

void load_checkpoint(const std::string& path, const V0Config& cfg,
                     V0Weights& w, float* d_m, float* d_v,
                     TrainStateMeta& meta, cudaStream_t stream) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("[CKPT ERROR] Cannot open " + path + " for reading");

    int32_t magic = 0;
    read_all(f, &magic, sizeof(magic));
    if (magic != kCkptMagic) {
        std::fclose(f);
        throw std::runtime_error("[CKPT ERROR] Bad checkpoint magic in " + path);
    }

    TrainStateMeta file_meta{};
    read_all(f, &file_meta, sizeof(file_meta));

    int64_t expected_params = static_cast<int64_t>(w.total_floats(cfg));
    if (file_meta.n_params != expected_params) {
        std::fclose(f);
        throw std::runtime_error("[CKPT ERROR] Parameter count mismatch in " + path);
    }
    meta = file_meta;

    for_each_v0_weight(cfg, w, [&](float* p, int64_t n, float) {
        read_f2d(f, p, n, stream);
    });
    const long opt_bytes = static_cast<long>(meta.n_params) * static_cast<long>(sizeof(float));
    if (d_m != nullptr) read_f2d(f, d_m, meta.n_params, stream);
    else if (std::fseek(f, opt_bytes, SEEK_CUR) != 0) {
        std::fclose(f);
        throw std::runtime_error("[CKPT ERROR] Failed skipping d_m in " + path);
    }
    if (d_v != nullptr) read_f2d(f, d_v, meta.n_params, stream);
    else if (std::fseek(f, opt_bytes, SEEK_CUR) != 0) {
        std::fclose(f);
        throw std::runtime_error("[CKPT ERROR] Failed skipping d_v in " + path);
    }
    std::fclose(f);

    // Maintain master <-> compute shadow weight coherence (Invariant V-3)
    v0_sync_compute_weights(cfg, w, stream);
}

} // namespace aphelion
