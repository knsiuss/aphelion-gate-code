#include "aphelion/router_checkpoint.hpp"
#include "aphelion/cuda_utils.hpp"
#include <cuda_runtime.h>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace aphelion {
namespace {

void write_tensor(std::ofstream& out, const float* d_ptr, int64_t n, std::vector<float>& buf) {
    buf.resize(static_cast<size_t>(n));
    CUDA_CHECK(cudaMemcpy(buf.data(), d_ptr, static_cast<size_t>(n) * sizeof(float), cudaMemcpyDeviceToHost));
    out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(n * sizeof(float)));
}

void read_tensor(std::ifstream& in, float* d_ptr, int64_t n, std::vector<float>& buf) {
    buf.resize(static_cast<size_t>(n));
    in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(n * sizeof(float)));
    if (!in) throw std::runtime_error("router_checkpoint: unexpected EOF while reading weights");
    CUDA_CHECK(cudaMemcpy(d_ptr, buf.data(), static_cast<size_t>(n) * sizeof(float), cudaMemcpyHostToDevice));
}

bool dims_match(const RouterCheckpointHeader& hdr, const V0Config& vc, const RouterConfig& rc) {
    return hdr.v0_n_layers == vc.n_layers &&
           hdr.v0_d_model == vc.d_model &&
           hdr.v0_d_ff == vc.d_ff &&
           hdr.v0_n_q_heads == vc.n_q_heads &&
           hdr.v0_n_kv_heads == vc.n_kv_heads &&
           hdr.v0_d_head == vc.d_head &&
           hdr.v0_vocab_size == vc.vocab_size &&
           hdr.r_n_layers == rc.n_layers &&
           hdr.r_d_model == rc.d_model &&
           hdr.r_d_ff == rc.d_ff &&
           hdr.r_n_heads == rc.n_heads;
}

} // namespace

RouterCheckpointHeader read_router_checkpoint_header(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("router_checkpoint: cannot open " + path);
    RouterCheckpointHeader hdr{};
    in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!in || hdr.magic != kRouterCkptMagic || hdr.version != kRouterCkptVersion) {
        throw std::runtime_error("router_checkpoint: invalid header in " + path);
    }
    return hdr;
}

void save_router_checkpoint(const std::string& path,
                            const V0Config& vcfg, const V0Weights& vw,
                            const RouterConfig& rcfg, const RouterWeights& rw,
                            float temperature, uint64_t step) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("router_checkpoint: cannot create " + path);

    RouterCheckpointHeader hdr{};
    hdr.magic         = kRouterCkptMagic;
    hdr.version       = kRouterCkptVersion;
    hdr.step          = step;
    hdr.v0_floats     = vw.total_floats(vcfg);
    hdr.router_floats = rw.total_floats(rcfg);
    hdr.temperature   = temperature;
    hdr.v0_n_layers   = static_cast<int32_t>(vcfg.n_layers);
    hdr.v0_d_model    = static_cast<int32_t>(vcfg.d_model);
    hdr.v0_d_ff       = static_cast<int32_t>(vcfg.d_ff);
    hdr.v0_n_q_heads  = static_cast<int32_t>(vcfg.n_q_heads);
    hdr.v0_n_kv_heads = static_cast<int32_t>(vcfg.n_kv_heads);
    hdr.v0_d_head     = static_cast<int32_t>(vcfg.d_head);
    hdr.v0_vocab_size = static_cast<int32_t>(vcfg.vocab_size);
    hdr.r_n_layers    = static_cast<int32_t>(rcfg.n_layers);
    hdr.r_d_model     = static_cast<int32_t>(rcfg.d_model);
    hdr.r_d_ff        = static_cast<int32_t>(rcfg.d_ff);
    hdr.r_n_heads     = static_cast<int32_t>(rcfg.n_heads);
    hdr.r_n_think_steps = static_cast<uint32_t>(std::max<int64_t>(1, rcfg.n_think_steps));

    out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));

    std::vector<float> buf;
    for_each_v0_weight(vcfg, vw, [&](const float* p, int64_t n, float) { write_tensor(out, p, n, buf); });
    for_each_router_weight(rcfg, rw, [&](const float* p, int64_t n) { write_tensor(out, p, n, buf); });
    if (!out) throw std::runtime_error("router_checkpoint: write failed for " + path);
}

void load_router_checkpoint(const std::string& path,
                            const V0Config& vcfg, V0Weights& vw,
                            const RouterConfig& rcfg, RouterWeights& rw,
                            float& temperature, uint64_t& step) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("router_checkpoint: cannot open " + path);

    RouterCheckpointHeader hdr{};
    in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!in || hdr.magic != kRouterCkptMagic || hdr.version != kRouterCkptVersion) {
        throw std::runtime_error("router_checkpoint: invalid header in " + path);
    }
    if (hdr.v0_floats != vw.total_floats(vcfg) ||
        hdr.router_floats != rw.total_floats(rcfg) ||
        !dims_match(hdr, vcfg, rcfg)) {
        throw std::runtime_error("router_checkpoint: config/dimension mismatch in " + path);
    }

    temperature = hdr.temperature;
    step        = hdr.step;

    std::vector<float> buf;
    for_each_v0_weight(vcfg, vw, [&](float* p, int64_t n, float) { read_tensor(in, p, n, buf); });
    for_each_router_weight(rcfg, rw, [&](float* p, int64_t n) { read_tensor(in, p, n, buf); });

    v0_sync_compute_weights(vcfg, vw);
    router_sync_compute_weights(rcfg, rw, rw.cw);
}

} // namespace aphelion
