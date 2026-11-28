#include "aphelion/arena.hpp"
#include "aphelion/cuda_utils.hpp"
#include "aphelion/precision.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main() {
    const int64_t N = 65536;
    aphelion::GpuArena arena;
    arena.init(16ULL * 1024 * 1024);

    auto d_in = arena.alloc<float>({N});
    auto d_bf16 = arena.alloc<__nv_bfloat16>({N});
    auto d_out = arena.alloc<float>({N});
    auto d_acc = arena.alloc<float>({N});

    std::vector<float> h_in(N), h_out(N), h_acc(N);
    for (int64_t i = 0; i < N; ++i) {
        h_in[i] = std::sin(static_cast<float>(i) * 0.017f) * 3.5f;
    }

    CUDA_CHECK(cudaMemcpy(d_in.data, h_in.data(), d_in.nbytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_acc.data, 0, d_acc.nbytes()));

    aphelion::cast_f32_to_bf16(d_bf16.data, d_in.data, N);
    aphelion::cast_bf16_to_f32(d_out.data, d_bf16.data, N);
    aphelion::accum_bf16_to_f32(d_acc.data, d_bf16.data, N);
    aphelion::accum_bf16_to_f32(d_acc.data, d_bf16.data, N);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out.data, d_out.nbytes(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_acc.data(), d_acc.data, d_acc.nbytes(), cudaMemcpyDeviceToHost));

    float max_rel = 0.0f, max_acc_diff = 0.0f;
    for (int64_t i = 0; i < N; ++i) {
        float denom = std::fmax(std::fabs(h_in[i]), 1e-4f);
        max_rel = std::fmax(max_rel, std::fabs(h_out[i] - h_in[i]) / denom);
        max_acc_diff = std::fmax(max_acc_diff, std::fabs(h_acc[i] - 2.0f * h_out[i]));
    }

    bool ok = (max_rel < 1e-2f) && (max_acc_diff < 1e-6f);
    std::printf("[%s] BF16 cast max_rel=%.3e | accum_diff=%.3e\n",
                ok ? "PASS" : "FAIL", max_rel, max_acc_diff);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}