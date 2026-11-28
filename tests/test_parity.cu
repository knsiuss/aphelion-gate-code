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
    read_exact(f, &magic, 4);
    read_exact(f, &N, 4);
    read_exact(f, &C, 4);
    read_exact(f, &eps, 4);

    size_t nc = static_cast<size_t>(N) * C;
    std::vector<float> h_x(nc), h_w(C), h_dy(nc), r_out(nc), r_rstd(N), r_dx(nc), r_dw(C);
    read_exact(f, h_x.data(), nc * 4);
    read_exact(f, h_w.data(), C * 4);
    read_exact(f, h_dy.data(), nc * 4);
    read_exact(f, r_out.data(), nc * 4);
    read_exact(f, r_rstd.data(), N * 4);
    read_exact(f, r_dx.data(), nc * 4);
    read_exact(f, r_dw.data(), C * 4);
    std::fclose(f);

    arena.reset();
    auto d_x = arena.alloc<float>({N, C});
    auto d_w = arena.alloc<float>({C});
    auto d_dy = arena.alloc<float>({N, C});
    auto d_out = arena.alloc<float>({N, C});
    auto d_rstd = arena.alloc<float>({N});
    auto d_dx = arena.alloc<float>({N, C});
    auto d_dw = arena.alloc<float>({C});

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

    bool ok = true;
    ok &= check_tensor("rmsnorm.out", g_out, r_out, 1e-4f);
    ok &= check_tensor("rmsnorm.rstd", g_rstd, r_rstd, 1e-4f);
    ok &= check_tensor("rmsnorm.dx", g_dx, r_dx, 1e-4f);
    ok &= check_tensor("rmsnorm.dw", g_dw, r_dw, 1e-4f);
    return ok;
}

bool test_gemm(const std::string& dir, aphelion::GpuArena& arena) {
    FILE* f = open_oracle(dir, "gemm.bin");
    int32_t magic, M, N, K;
    read_exact(f, &magic, 4);
    read_exact(f, &M, 4);
    read_exact(f, &N, 4);
    read_exact(f, &K, 4);

    size_t mk = static_cast<size_t>(M) * K;
    size_t nk = static_cast<size_t>(N) * K;
    size_t mn = static_cast<size_t>(M) * N;
    std::vector<float> h_x(mk), h_w(nk), h_dy(mn), r_y(mn), r_dx(mk), r_dw(nk);
    read_exact(f, h_x.data(), mk * 4);
    read_exact(f, h_w.data(), nk * 4);
    read_exact(f, h_dy.data(), mn * 4);
    read_exact(f, r_y.data(), mn * 4);
    read_exact(f, r_dx.data(), mk * 4);
    read_exact(f, r_dw.data(), nk * 4);
    std::fclose(f);

    arena.reset();
    size_t ws_bytes = 4ULL * 1024 * 1024;
    void* ws = arena.alloc_raw(ws_bytes);
    aphelion::BlasContext ctx;
    ctx.init(ws, ws_bytes);

    auto d_x = arena.alloc<float>({M, K});
    auto d_w = arena.alloc<float>({N, K});
    auto d_dy = arena.alloc<float>({M, N});
    auto d_y = arena.alloc<float>({M, N});
    auto d_dx = arena.alloc<float>({M, K});
    auto d_dw = arena.alloc<float>({N, K});

    CUDA_CHECK(cudaMemcpy(d_x.data, h_x.data(), d_x.nbytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w.data, h_w.data(), d_w.nbytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dy.data, h_dy.data(), d_dy.nbytes(), cudaMemcpyHostToDevice));

    aphelion::gemm_forward(ctx, d_y.data, d_x.data, d_w.data, M, N, K);
    aphelion::gemm_backward(ctx, d_dx.data, d_dw.data, d_dy.data, d_x.data, d_w.data, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());
    ctx.destroy();

    std::vector<float> g_y(mn), g_dx(mk), g_dw(nk);
    CUDA_CHECK(cudaMemcpy(g_y.data(), d_y.data, d_y.nbytes(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_dx.data(), d_dx.data, d_dx.nbytes(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_dw.data(), d_dw.data, d_dw.nbytes(), cudaMemcpyDeviceToHost));

    bool ok = true;
    ok &= check_tensor("gemm.y", g_y, r_y, 1e-4f);
    ok &= check_tensor("gemm.dx", g_dx, r_dx, 1e-4f);
    ok &= check_tensor("gemm.dw", g_dw, r_dw, 1e-4f);
    return ok;
}

bool test_swiglu(const std::string& dir, aphelion::GpuArena& arena) {
    FILE* f = open_oracle(dir, "swiglu.bin");
    int32_t magic, numel;
    read_exact(f, &magic, 4);
    read_exact(f, &numel, 4);

    size_t n = static_cast<size_t>(numel);
    std::vector<float> h_g(n), h_u(n), h_dy(n), r_out(n), r_dg(n), r_du(n);
    read_exact(f, h_g.data(), n * 4);
    read_exact(f, h_u.data(), n * 4);
    read_exact(f, h_dy.data(), n * 4);
    read_exact(f, r_out.data(), n * 4);
    read_exact(f, r_dg.data(), n * 4);
    read_exact(f, r_du.data(), n * 4);
    std::fclose(f);

    arena.reset();
    auto d_g = arena.alloc<float>({numel});
    auto d_u = arena.alloc<float>({numel});
    auto d_dy = arena.alloc<float>({numel});
    auto d_out = arena.alloc<float>({numel});
    auto d_dg = arena.alloc<float>({numel});
    auto d_du = arena.alloc<float>({numel});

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

    bool ok = true;
    ok &= check_tensor("swiglu.out", g_out, r_out, 1e-4f);
    ok &= check_tensor("swiglu.dg", g_dg, r_dg, 1e-4f);
    ok &= check_tensor("swiglu.du", g_du, r_du, 1e-4f);
    return ok;
}

} // namespace

int main(int argc, char** argv) {
    static_assert(!aphelion::kUseBf16, "FP32 parity harness requires APHELION_USE_BF16=OFF");
    std::string dir = (argc > 1) ? argv[1] : "/tmp/aphelion_oracles";

    aphelion::GpuArena arena;
    arena.init(32ULL * 1024 * 1024);

    bool ok = true;
    ok &= test_rmsnorm(dir, arena);
    ok &= test_gemm(dir, arena);
    ok &= test_swiglu(dir, arena);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}