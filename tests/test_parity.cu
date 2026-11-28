#include "aphelion/arena.hpp"
#include "aphelion/cuda_utils.hpp"
#include "aphelion/kernels.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

void read_exact(FILE* f, void* dst, size_t bytes) {
    if (std::fread(dst, 1, bytes, f) != bytes) {
        std::fprintf(stderr, "[ERROR] Unexpected EOF reading oracle file\n");
        std::exit(EXIT_FAILURE);
    }
}

FILE* open_oracle(const std::string& dir, const char* name) {
    std::string path = dir + "/" + name;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        std::fprintf(stderr, "[ERROR] Cannot open %s\n", path.c_str());
        std::exit(EXIT_FAILURE);
    }
    return f;
}

bool check_tensor(const char* name, const std::vector<float>& got,
                  const std::vector<float>& ref, float tol) {
    float max_err = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        float err = std::fabs(got[i] - ref[i]);
        if (err > max_err) max_err = err;
    }
    bool pass = max_err < tol;
    std::printf("[%s] %-14s max_abs_err = %.3e (tol = %.1e)\n",
                pass ? "PASS" : "FAIL", name, max_err, tol);
    return pass;
}

bool test_rmsnorm(const std::string& dir, aphelion::GpuArena& arena) {
    FILE* f = open_oracle(dir, "rmsnorm.bin");
    int32_t magic, N, C;
    float eps;
    read_exact(f, &magic, 4); read_exact(f, &N, 4); read_exact(f, &C, 4); read_exact(f, &eps, 4);
    size_t nc = static_cast<size_t>(N) * C;
    std::vector<float> h_x(nc), h_w(C), h_dy(nc), r_out(nc), r_rstd(N), r_dx(nc), r_dw(C);
    read_exact(f, h_x.data(), nc * 4); read_exact(f, h_w.data(), C * 4); read_exact(f, h_dy.data(), nc * 4);
    read_exact(f, r_out.data(), nc * 4); read_exact(f, r_rstd.data(), N * 4);
    read_exact(f, r_dx.data(), nc * 4); read_exact(f, r_dw.data(), C * 4);
    std::fclose(f);

    arena.reset();
    auto d_x = arena.alloc<float>({N, C}); auto d_w = arena.alloc<float>({C}); auto d_dy = arena.alloc<float>({N, C});
    auto d_out = arena.alloc<float>({N, C}); auto d_rstd = arena.alloc<float>({N});
    auto d_dx = arena.alloc<float>({N, C}); auto d_dw = arena.alloc<float>({C});
    CUDA_CHECK(cudaMemcpy(d_x.data, h_x.data(), d_x.nbytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w.data, h_w.data(), d_w.nbytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dy.data, h_dy.data(), d_dy.nbytes(), cudaMemcpyHostToDevice));
    aphelion::rmsnorm_forward(d_out.data, d_rstd.data, d_x.data, d_w.data, N, C, eps);
    aphelion::rmsnorm_backward(d_dx.data, d_dw.data, d_dy.data, d_x.data, d_w.data, d_rstd.data, N, C);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> g_out(nc), g_rstd(N), g_dx(nc), g_dw(C);
    CUDA_CHECK(cudaMemcpy(g_out.data(), d_out.data, d_out.nbytes(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_rstd.data(), d_rstd.data, d_rstd.nbytes(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_dx.data(), d_dx.data, d_dx.nbytes(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_dw.data(), d_dw.data, d_dw.nbytes(), cudaMemcpyDeviceToHost));
    return check_tensor("rmsnorm.out", g_out, r_out, 1e-4f) &
           check_tensor("rmsnorm.rstd", g_rstd, r_rstd, 1e-4f) &
           check_tensor("rmsnorm.dx", g_dx, r_dx, 1e-4f) &
           check_tensor("rmsnorm.dw", g_dw, r_dw, 1e-4f);
}

bool test_gemm(const std::string& dir, aphelion::GpuArena& arena) {
    FILE* f = open_oracle(dir, "gemm.bin");
    int32_t magic, M, N, K;
    read_exact(f, &magic, 4); read_exact(f, &M, 4); read_exact(f, &N, 4); read_exact(f, &K, 4);
    size_t mk = static_cast<size_t>(M) * K, nk = static_cast<size_t>(N) * K, mn = static_cast<size_t>(M) * N;
    std::vector<float> h_x(mk), h_w(nk), h_dy(mn), r_y(mn), r_dx(mk), r_dw(nk);
    read_exact(f, h_x.data(), mk * 4); read_exact(f, h_w.data(), nk * 4); read_exact(f, h_dy.data(), mn * 4);
    read_exact(f, r_y.data(), mn * 4); read_exact(f, r_dx.data(), mk * 4); read_exact(f, r_dw.data(), nk * 4);
    std::fclose(f);

    arena.reset();
    size_t ws_bytes = 4ULL * 1024 * 1024;
    aphelion::BlasContext ctx; ctx.init(arena.alloc_raw(ws_bytes), ws_bytes);
    auto d_x = arena.alloc<float>({M, K}); auto d_w = arena.alloc<float>({N, K}); auto d_dy = arena.alloc<float>({M, N});
    auto d_y = arena.alloc<float>({M, N}); auto d_dx = arena.alloc<float>({M, K}); auto d_dw = arena.alloc<float>({N, K});
    CUDA_CHECK(cudaMemcpy(d_x.data, h_x.data(), d_x.nbytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w.data, h_w.data(), d_w.nbytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dy.data, h_dy.data(), d_dy.nbytes(), cudaMemcpyHostToDevice));
    aphelion::gemm_forward(ctx, d_y.data, d_x.data, d_w.data, M, N, K);
    aphelion::gemm_backward(ctx, d_dx.data, d_dw.data, d_dy.data, d_x.data, d_w.data, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize()); ctx.destroy();

    std::vector<float> g_y(mn), g_dx(mk), g_dw(nk);
    CUDA_CHECK(cudaMemcpy(g_y.data(), d_y.data, d_y.nbytes(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_dx.data(), d_dx.data, d_dx.nbytes(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_dw.data(), d_dw.data, d_dw.nbytes(), cudaMemcpyDeviceToHost));
    return check_tensor("gemm.y", g_y, r_y, 1e-4f) &
           check_tensor("gemm.dx", g_dx, r_dx, 1e-4f) &
           check_tensor("gemm.dw", g_dw, r_dw, 1e-4f);
}

bool test_swiglu(const std::string& dir, aphelion::GpuArena& arena) {
    FILE* f = open_oracle(dir, "swiglu.bin");
    int32_t magic, numel;
    read_exact(f, &magic, 4); read_exact(f, &numel, 4);
    size_t n = static_cast<size_t>(numel);
    std::vector<float> h_g(n), h_u(n), h_dy(n), r_out(n), r_dg(n), r_du(n);
    read_exact(f, h_g.data(), n * 4); read_exact(f, h_u.data(), n * 4); read_exact(f, h_dy.data(), n * 4);
    read_exact(f, r_out.data(), n * 4); read_exact(f, r_dg.data(), n * 4); read_exact(f, r_du.data(), n * 4);
    std::fclose(f);

    arena.reset();
    auto d_g = arena.alloc<float>({numel}); auto d_u = arena.alloc<float>({numel}); auto d_dy = arena.alloc<float>({numel});
    auto d_out = arena.alloc<float>({numel}); auto d_dg = arena.alloc<float>({numel}); auto d_du = arena.alloc<float>({numel});
    CUDA_CHECK(cudaMemcpy(d_g.data, h_g.data(), d_g.nbytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_u.data, h_u.data(), d_u.nbytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dy.data, h_dy.data(), d_dy.nbytes(), cudaMemcpyHostToDevice));
    aphelion::swiglu_forward(d_out.data, d_g.data, d_u.data, numel);
    aphelion::swiglu_backward(d_dg.data, d_du.data, d_dy.data, d_g.data, d_u.data, numel);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> g_out(n), g_dg(n), g_du(n);
    CUDA_CHECK(cudaMemcpy(g_out.data(), d_out.data, d_out.nbytes(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_dg.data(), d_dg.data, d_dg.nbytes(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_du.data(), d_du.data, d_du.nbytes(), cudaMemcpyDeviceToHost));
    return check_tensor("swiglu.out", g_out, r_out, 1e-4f) &
           check_tensor("swiglu.dg", g_dg, r_dg, 1e-4f) &
           check_tensor("swiglu.du", g_du, r_du, 1e-4f);
}

bool test_rope_qknorm(const std::string& dir, aphelion::GpuArena& arena) {
    FILE* f = open_oracle(dir, "rope_qknorm.bin");
    int32_t magic, B, T, H, D; float eps, theta;
    read_exact(f, &magic, 4); read_exact(f, &B, 4); read_exact(f, &T, 4); read_exact(f, &H, 4); read_exact(f, &D, 4);
    read_exact(f, &eps, 4); read_exact(f, &theta, 4);
    size_t n = static_cast<size_t>(B) * T * H * D, bth = static_cast<size_t>(B) * T * H;
    std::vector<float> h_x(n), h_w(D), h_do(n), r_out(n), r_rstd(bth), r_dx(n), r_dw(D);
    read_exact(f, h_x.data(), n * 4); read_exact(f, h_w.data(), D * 4); read_exact(f, h_do.data(), n * 4);
    read_exact(f, r_out.data(), n * 4); read_exact(f, r_rstd.data(), bth * 4);
    read_exact(f, r_dx.data(), n * 4); read_exact(f, r_dw.data(), D * 4);
    std::fclose(f);

    arena.reset();
    auto d_x = arena.alloc<float>({B, T, H, D}); auto d_w = arena.alloc<float>({D}); auto d_do = arena.alloc<float>({B, T, H, D});
    auto d_out = arena.alloc<float>({B, T, H, D}); auto d_rstd = arena.alloc<float>({B, T, H});
    auto d_dx = arena.alloc<float>({B, T, H, D}); auto d_dw = arena.alloc<float>({D});
    CUDA_CHECK(cudaMemcpy(d_x.data, h_x.data(), d_x.nbytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w.data, h_w.data(), d_w.nbytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_do.data, h_do.data(), d_do.nbytes(), cudaMemcpyHostToDevice));
    aphelion::rope_qknorm_forward(d_out.data, d_rstd.data, d_x.data, d_w.data, B, T, H, D, eps, theta);
    aphelion::rope_qknorm_backward(d_dx.data, d_dw.data, d_do.data, d_x.data, d_w.data, d_rstd.data, B, T, H, D, theta);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> g_out(n), g_rstd(bth), g_dx(n), g_dw(D);
    CUDA_CHECK(cudaMemcpy(g_out.data(), d_out.data, d_out.nbytes(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_rstd.data(), d_rstd.data, d_rstd.nbytes(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_dx.data(), d_dx.data, d_dx.nbytes(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_dw.data(), d_dw.data, d_dw.nbytes(), cudaMemcpyDeviceToHost));
    return check_tensor("rope.out", g_out, r_out, 1e-4f) &
           check_tensor("rope.rstd", g_rstd, r_rstd, 1e-4f) &
           check_tensor("rope.dx", g_dx, r_dx, 1e-4f) &
           check_tensor("rope.dw", g_dw, r_dw, 1e-4f);
}

bool test_attention(const std::string& dir, aphelion::GpuArena& arena) {
    FILE* f = open_oracle(dir, "attention.bin");
    int32_t magic, B, T, H_q, H_kv, D, prefix_len;
    read_exact(f, &magic, 4); read_exact(f, &B, 4); read_exact(f, &T, 4); read_exact(f, &H_q, 4);
    read_exact(f, &H_kv, 4); read_exact(f, &D, 4); read_exact(f, &prefix_len, 4);
    size_t nq = static_cast<size_t>(B) * T * H_q * D, nkv = static_cast<size_t>(B) * T * H_kv * D, nlse = static_cast<size_t>(B) * H_q * T;
    std::vector<float> h_q(nq), h_k(nkv), h_v(nkv), h_do(nq), r_out(nq), r_lse(nlse), r_dq(nq), r_dk(nkv), r_dv(nkv);
    read_exact(f, h_q.data(), nq * 4); read_exact(f, h_k.data(), nkv * 4); read_exact(f, h_v.data(), nkv * 4);
    read_exact(f, h_do.data(), nq * 4); read_exact(f, r_out.data(), nq * 4); read_exact(f, r_lse.data(), nlse * 4);
    read_exact(f, r_dq.data(), nq * 4); read_exact(f, r_dk.data(), nkv * 4); read_exact(f, r_dv.data(), nkv * 4);
    std::fclose(f);

    arena.reset();
    auto d_q = arena.alloc<float>({B, T, H_q, D}); auto d_k = arena.alloc<float>({B, T, H_kv, D});
    auto d_v = arena.alloc<float>({B, T, H_kv, D}); auto d_do = arena.alloc<float>({B, T, H_q, D});
    auto d_out = arena.alloc<float>({B, T, H_q, D}); auto d_lse = arena.alloc<float>({B, H_q, T});
    auto d_delta = arena.alloc<float>({B, H_q, T}); auto d_dq = arena.alloc<float>({B, T, H_q, D});
    auto d_dk = arena.alloc<float>({B, T, H_kv, D}); auto d_dv = arena.alloc<float>({B, T, H_kv, D});
    CUDA_CHECK(cudaMemcpy(d_q.data, h_q.data(), d_q.nbytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k.data, h_k.data(), d_k.nbytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v.data, h_v.data(), d_v.nbytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_do.data, h_do.data(), d_do.nbytes(), cudaMemcpyHostToDevice));
    aphelion::attention_forward(d_out.data, d_lse.data, d_q.data, d_k.data, d_v.data, B, T, H_q, H_kv, D, prefix_len);
    aphelion::attention_backward(d_dq.data, d_dk.data, d_dv.data, d_delta.data, d_do.data, d_out.data,
                                 d_q.data, d_k.data, d_v.data, d_lse.data, B, T, H_q, H_kv, D, prefix_len);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> g_out(nq), g_lse(nlse), g_dq(nq), g_dk(nkv), g_dv(nkv);
    CUDA_CHECK(cudaMemcpy(g_out.data(), d_out.data, d_out.nbytes(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_lse.data(), d_lse.data, d_lse.nbytes(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_dq.data(), d_dq.data, d_dq.nbytes(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_dk.data(), d_dk.data, d_dk.nbytes(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_dv.data(), d_dv.data, d_dv.nbytes(), cudaMemcpyDeviceToHost));
    return check_tensor("attn.out", g_out, r_out, 1e-4f) & check_tensor("attn.lse", g_lse, r_lse, 1e-4f) &
           check_tensor("attn.dq", g_dq, r_dq, 1e-4f) & check_tensor("attn.dk", g_dk, r_dk, 1e-4f) &
           check_tensor("attn.dv", g_dv, r_dv, 1e-4f);
}

bool test_chunked_ce(const std::string& dir, aphelion::GpuArena& arena) {
    FILE* f = open_oracle(dir, "chunked_ce.bin");
    int32_t magic, N, D, V, chunk_rows;
    read_exact(f, &magic, 4); read_exact(f, &N, 4); read_exact(f, &D, 4); read_exact(f, &V, 4); read_exact(f, &chunk_rows, 4);
    size_t nd = static_cast<size_t>(N) * D, vd = static_cast<size_t>(V) * D;
    std::vector<int32_t> h_tgt(N); std::vector<float> h_h(nd), h_w(vd), r_loss(1), r_dh(nd), r_dw(vd);
    read_exact(f, h_tgt.data(), N * 4); read_exact(f, h_h.data(), nd * 4); read_exact(f, h_w.data(), vd * 4);
    read_exact(f, r_loss.data(), 4); read_exact(f, r_dh.data(), nd * 4); read_exact(f, r_dw.data(), vd * 4);
    std::fclose(f);

    arena.reset();
    size_t ws_bytes = 4ULL * 1024 * 1024;
    aphelion::BlasContext ctx; ctx.init(arena.alloc_raw(ws_bytes), ws_bytes);
    auto d_tgt = arena.alloc<int32_t>({N}); auto d_h = arena.alloc<float>({N, D}); auto d_w = arena.alloc<float>({V, D});
    auto d_loss = arena.alloc<float>({1}); auto d_dh = arena.alloc<float>({N, D});
    auto d_dw = arena.alloc<float>({V, D}); auto d_scr = arena.alloc<float>({chunk_rows, V});
    auto d_dw_tmp = arena.alloc<float>({V, D});
    CUDA_CHECK(cudaMemcpy(d_tgt.data, h_tgt.data(), d_tgt.nbytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_h.data, h_h.data(), d_h.nbytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w.data, h_w.data(), d_w.nbytes(), cudaMemcpyHostToDevice));
    aphelion::chunked_ce_forward_backward(ctx, d_loss.data, d_dh.data, d_dw.data, d_scr.data, d_dw_tmp.data,
                                          d_h.data, d_w.data, d_tgt.data, N, D, V, chunk_rows);
    CUDA_CHECK(cudaDeviceSynchronize()); ctx.destroy();

    std::vector<float> g_loss(1), g_dh(nd), g_dw(vd);
    CUDA_CHECK(cudaMemcpy(g_loss.data(), d_loss.data, 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_dh.data(), d_dh.data, d_dh.nbytes(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_dw.data(), d_dw.data, d_dw.nbytes(), cudaMemcpyDeviceToHost));
    return check_tensor("ce.loss", g_loss, r_loss, 1e-4f) &
           check_tensor("ce.dh", g_dh, r_dh, 1e-4f) & check_tensor("ce.dw", g_dw, r_dw, 1e-4f);
}

bool test_adamw(const std::string& dir, aphelion::GpuArena& arena) {
    FILE* f = open_oracle(dir, "adamw.bin");
    int32_t magic, numel, step; float lr, b1, b2, eps, wd;
    read_exact(f, &magic, 4); read_exact(f, &numel, 4); read_exact(f, &lr, 4); read_exact(f, &b1, 4);
    read_exact(f, &b2, 4); read_exact(f, &eps, 4); read_exact(f, &wd, 4); read_exact(f, &step, 4);
    size_t n = static_cast<size_t>(numel);
    std::vector<float> h_p(n), h_m(n), h_v(n), h_g(n), r_p(n), r_m(n), r_v(n);
    read_exact(f, h_p.data(), n * 4); read_exact(f, h_m.data(), n * 4); read_exact(f, h_v.data(), n * 4);
    read_exact(f, h_g.data(), n * 4); read_exact(f, r_p.data(), n * 4); read_exact(f, r_m.data(), n * 4); read_exact(f, r_v.data(), n * 4);
    std::fclose(f);

    arena.reset();
    auto d_p = arena.alloc<float>({numel}); auto d_m = arena.alloc<float>({numel});
    auto d_v = arena.alloc<float>({numel}); auto d_g = arena.alloc<float>({numel});
    CUDA_CHECK(cudaMemcpy(d_p.data, h_p.data(), d_p.nbytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_m.data, h_m.data(), d_m.nbytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v.data, h_v.data(), d_v.nbytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g.data, h_g.data(), d_g.nbytes(), cudaMemcpyHostToDevice));
    aphelion::adamw_step(d_p.data, d_m.data, d_v.data, d_g.data, numel, lr, b1, b2, eps, wd, step);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> g_p(n), g_m(n), g_v(n);
    CUDA_CHECK(cudaMemcpy(g_p.data(), d_p.data, d_p.nbytes(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_m.data(), d_m.data, d_m.nbytes(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_v.data(), d_v.data, d_v.nbytes(), cudaMemcpyDeviceToHost));
    return check_tensor("adamw.p", g_p, r_p, 1e-4f) &
           check_tensor("adamw.m", g_m, r_m, 1e-4f) & check_tensor("adamw.v", g_v, r_v, 1e-4f);
}

} // namespace

int main(int argc, char** argv) {
    static_assert(!aphelion::kUseBf16, "FP32 parity harness requires APHELION_USE_BF16=OFF");
    std::string dir = (argc > 1) ? argv[1] : "/tmp/aphelion_oracles";
    aphelion::GpuArena arena;
    arena.init(32ULL * 1024 * 1024);
    bool ok = test_rmsnorm(dir, arena) & test_gemm(dir, arena) & test_swiglu(dir, arena) &
              test_rope_qknorm(dir, arena) & test_attention(dir, arena) &
              test_chunked_ce(dir, arena) & test_adamw(dir, arena);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}