#include "aphelion/kernels.hpp"
#include <cstdio>
#include <cstdlib>

namespace aphelion {
namespace {

constexpr cudaDataType_t kDataType = kUseBf16 ? CUDA_R_16BF : CUDA_R_32F;

// Column-major cuBLASLt matmul: C [m, n] = alpha * opA(A) @ opB(B) + beta * C
void lt_matmul(const BlasContext& ctx, cublasOperation_t op_a,
               cublasOperation_t op_b, int64_t m, int64_t n, int64_t k,
               const scalar_t* a, int64_t lda, const scalar_t* b, int64_t ldb,
               scalar_t* c, int64_t ldc, float beta, cudaStream_t stream) {
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;

    CUBLAS_CHECK(cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b)));

    uint64_t a_rows = (op_a == CUBLAS_OP_N) ? m : k;
    uint64_t a_cols = (op_a == CUBLAS_OP_N) ? k : m;
    uint64_t b_rows = (op_b == CUBLAS_OP_N) ? k : n;
    uint64_t b_cols = (op_b == CUBLAS_OP_N) ? n : k;

    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&a_desc, kDataType, a_rows, a_cols, lda));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&b_desc, kDataType, b_rows, b_cols, ldb));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&c_desc, kDataType, m, n, ldc));

    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &ctx.workspace_bytes, sizeof(ctx.workspace_bytes)));

    cublasLtMatmulHeuristicResult_t heur{};
    int returned = 0;
    CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
        ctx.handle, op_desc, a_desc, b_desc, c_desc, c_desc, pref, 1, &heur, &returned));

    if (returned == 0) {
        std::fprintf(stderr, "[cuBLASLt ERROR] No heuristic found for GEMM (%lldx%lldx%lld)\n",
                     static_cast<long long>(m), static_cast<long long>(n),
                     static_cast<long long>(k));
        std::exit(EXIT_FAILURE);
    }

    float alpha = 1.0f;
    CUBLAS_CHECK(cublasLtMatmul(
        ctx.handle, op_desc, &alpha, a, a_desc, b, b_desc, &beta, c, c_desc, c, c_desc,
        &heur.algo, ctx.workspace, ctx.workspace_bytes, stream));

    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(c_desc);
    cublasLtMatrixLayoutDestroy(b_desc);
    cublasLtMatrixLayoutDestroy(a_desc);
    cublasLtMatmulDescDestroy(op_desc);
}

} // namespace

void BlasContext::init(void* workspace_ptr, size_t bytes) {
    CUBLAS_CHECK(cublasLtCreate(&handle));
    workspace = workspace_ptr;
    workspace_bytes = bytes;
}

void BlasContext::destroy() {
    if (handle != nullptr) {
        cublasLtDestroy(handle);
        handle = nullptr;
    }
}

void gemm_forward(const BlasContext& ctx, scalar_t* y, const scalar_t* x,
                  const scalar_t* w, int64_t M, int64_t N, int64_t K,
                  cudaStream_t stream) {
    // Row-major Y[M,N] = X[M,K] @ W[N,K]^T -> Col-major Y[N,M] = W[K,N]^T @ X[K,M]
    lt_matmul(ctx, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, w, K, x, K, y, N, 0.0f, stream);
}

void gemm_backward(const BlasContext& ctx, scalar_t* dx, scalar_t* dw,
                   const scalar_t* dy, const scalar_t* x, const scalar_t* w,
                   int64_t M, int64_t N, int64_t K, bool accum_dw,
                   cudaStream_t stream) {
    // Row-major dX[M,K] = dY[M,N] @ W[N,K] -> Col-major dX[K,M] = W[K,N] @ dY[N,M]
    if (dx != nullptr) {
        lt_matmul(ctx, CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, w, K, dy, N, dx, K, 0.0f, stream);
    }

    // Row-major dW[N,K] = dY[M,N]^T @ X[M,K] -> Col-major dW[K,N] = X[K,M] @ dY[N,M]^T
    if (dw != nullptr) {
        float beta = accum_dw ? 1.0f : 0.0f;
        lt_matmul(ctx, CUBLAS_OP_N, CUBLAS_OP_T, K, N, M, x, K, dy, N, dw, K, beta, stream);
    }
}

} // namespace aphelion