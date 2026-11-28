#include "aphelion/router_checkpoint.hpp"
#include "aphelion/cuda_utils.hpp"
#include <cuda_runtime.h>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace aphelion {
namespace {

template <typename Fn>
void for_each_v0_weight(const V0Config& c, const V0Weights& w, Fn&& fn) {
    int64_t L = c.n_layers, D = c.d_model, D_ff = c.d_ff;
    int64_t q_dim = c.n_q_heads * c.d_head, kv_dim = c.n_kv_heads * c.d_head;
    fn(w.tok_emb, c.vocab_size * D);
    fn(w.final_norm, D);
    fn(w.attn_norm, L * D);
    fn(w.wq, L * q_dim * D);
    fn(w.wk, L * kv_dim * D);
    fn(w.wv, L * kv_dim * D);
    fn(w.wo, L * D * q_dim);
    fn(w.q_norm, L * c.d_head);
    fn(w.k_norm, L * c.d_head);
    fn(w.ffn_norm, L * D);
    fn(w.w_gate, L * D_ff * D);
    fn(w.w_up, L * D_ff * D);
    fn(w.w_down, L * D * D_ff);
}

template <typename Fn>
void for_each_router_weight(const RouterConfig& c, const RouterWeights& w, Fn&& fn) {
    int64_t L = c.n_layers, D = c.d_model, D_ff = c.d_ff;
    fn(w.attn_norm, L * D);
    fn(w.wq, L * D * D);
    fn(w.wk, L * D * D);
    fn(w.wv, L * D * D);
    fn(w.wo, L * D * D);
    fn(w.ffn_norm, L * D);
    fn(w.w_gate, L * D_ff * D);
    fn(w.w_up, L * D_ff * D);
    fn(w.w_down, L * D * D_ff);
    fn(w.ptr_q_norm, D);
    fn(w.ptr_k_norm, D);
    fn(w.w_ptr_q, D * D);
    fn(w.w_ptr_k, D * D);
}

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

    out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));

    std::vector<float> buf;
    for_each_v0_weight(vcfg, vw, [&](const float* p, int64_t n) { write_tensor(out, p, n, buf); });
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
    if (hdr.v0_floats != vw.total_floats(vcfg) || hdr.router_floats != rw.total_floats(rcfg)) {
        throw std::runtime_error("router_checkpoint: config/parameter count mismatch in " + path);
    }

    temperature = hdr.temperature;
    step        = hdr.step;

    std::vector<float> buf;
    for_each_v0_weight(vcfg, vw, [&](float* p, int64_t n) { read_tensor(in, p, n, buf); });
    for_each_router_weight(rcfg, rw, [&](float* p, int64_t n) { read_tensor(in, p, n, buf); });

    v0_sync_compute_weights(vcfg, vw);
    router_sync_compute_weights(rcfg, rw, rw.cw);
}

} // namespace aphelion