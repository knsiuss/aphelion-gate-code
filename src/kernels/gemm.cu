#include "aphelion/kernels.hpp"
#include <cstdio>
#include <cstdlib>
#include <unordered_map>

namespace aphelion {

namespace {

constexpr cudaDataType_t kDataType =
    kUseBf16 ? CUDA_R_16BF : (kUseFp16 ? CUDA_R_16F : CUDA_R_32F);

struct GemmKey {
    int op_a;
    int op_b;
    int c_type;
    int64_t m, n, k;
    int64_t lda, ldb, ldc;

    bool operator==(const GemmKey& o) const {
        return op_a == o.op_a && op_b == o.op_b && c_type == o.c_type &&
               m == o.m && n == o.n && k == o.k &&
               lda == o.lda && ldb == o.ldb && ldc == o.ldc;
    }
};

struct GemmKeyHash {
    size_t operator()(const GemmKey& k) const {
        uint64_t h = static_cast<uint64_t>(k.op_a) * 31ULL + static_cast<uint64_t>(k.op_b);
        auto mix = [&](int64_t v) {
            h ^= static_cast<uint64_t>(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        };
        mix(k.c_type);
        mix(k.m); mix(k.n); mix(k.k);
        mix(k.lda); mix(k.ldb); mix(k.ldc);
        return static_cast<size_t>(h);
    }
};

struct GemmPlan {
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulAlgo_t algo{};
};

} // namespace

struct BlasPlanCache {
    std::unordered_map<GemmKey, GemmPlan, GemmKeyHash> plans;
};

namespace {

const GemmPlan& get_or_create_plan(const BlasContext& ctx, cublasOperation_t op_a,
                                   cublasOperation_t op_b, cudaDataType_t c_type,
                                   int64_t m, int64_t n,
                                   int64_t k, int64_t lda, int64_t ldb, int64_t ldc) {
    GemmKey key{static_cast<int>(op_a), static_cast<int>(op_b), static_cast<int>(c_type),
                m, n, k, lda, ldb, ldc};
    auto& map = ctx.cache->plans;
    auto it = map.find(key);
    if (it != map.end()) return it->second;

    GemmPlan plan{};
    CUBLAS_CHECK(cublasLtMatmulDescCreate(&plan.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b)));

    uint64_t a_rows = (op_a == CUBLAS_OP_N) ? m : k;
    uint64_t a_cols = (op_a == CUBLAS_OP_N) ? k : m;
    uint64_t b_rows = (op_b == CUBLAS_OP_N) ? k : n;
    uint64_t b_cols = (op_b == CUBLAS_OP_N) ? n : k;

    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.a_desc, kDataType, a_rows, a_cols, lda));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.b_desc, kDataType, b_rows, b_cols, ldb));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.c_desc, c_type, m, n, ldc));

    cublasLtMatmulPreference_t pref = nullptr;
    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &ctx.workspace_bytes, sizeof(ctx.workspace_bytes)));

    cublasLtMatmulHeuristicResult_t heur{};
    int returned = 0;
    CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
        ctx.handle, plan.op_desc, plan.a_desc, plan.b_desc,
        plan.c_desc, plan.c_desc, pref, 1, &heur, &returned));
    cublasLtMatmulPreferenceDestroy(pref);

    if (returned == 0) {
        std::fprintf(stderr, "[cuBLASLt ERROR] No heuristic found for GEMM (%lldx%lldx%lld)\n",
                     static_cast<long long>(m), static_cast<long long>(n),
                     static_cast<long long>(k));
        std::exit(EXIT_FAILURE);
    }

    plan.algo = heur.algo;
    auto [inserted, _] = map.emplace(key, plan);
    return inserted->second;
}

void lt_matmul(const BlasContext& ctx, cublasOperation_t op_a,
               cublasOperation_t op_b, int64_t m, int64_t n, int64_t k,
               const scalar_t* a, int64_t lda, const scalar_t* b, int64_t ldb,
               void* c, int64_t ldc, cudaDataType_t c_type, float beta,
               cudaStream_t stream) {
    const GemmPlan& plan = get_or_create_plan(ctx, op_a, op_b, c_type, m, n, k, lda, ldb, ldc);
    float alpha = 1.0f;
    CUBLAS_CHECK(cublasLtMatmul(
        ctx.handle, plan.op_desc, &alpha, a, plan.a_desc, b, plan.b_desc,
        &beta, c, plan.c_desc, c, plan.c_desc,
        &plan.algo, ctx.workspace, ctx.workspace_bytes, stream));
}

} // namespace

void BlasContext::init(void* workspace_ptr, size_t bytes) {
    CUBLAS_CHECK(cublasLtCreate(&handle));
    workspace = workspace_ptr;
    workspace_bytes = bytes;
    cache = new BlasPlanCache();
}

void BlasContext::destroy() {
    if (cache != nullptr) {
        for (auto& [_, plan] : cache->plans) {
            cublasLtMatrixLayoutDestroy(plan.c_desc);
            cublasLtMatrixLayoutDestroy(plan.b_desc);
            cublasLtMatrixLayoutDestroy(plan.a_desc);
            cublasLtMatmulDescDestroy(plan.op_desc);
        }
        delete cache;
        cache = nullptr;
    }
    if (handle != nullptr) {
        cublasLtDestroy(handle);
        handle = nullptr;
    }
}

void gemm_forward(const BlasContext& ctx, scalar_t* y, const scalar_t* x,
                  const scalar_t* w, int64_t M, int64_t N, int64_t K,
                  cudaStream_t stream) {
    lt_matmul(ctx, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, w, K, x, K, y, N, kDataType, 0.0f, stream);
}

void gemm_backward(const BlasContext& ctx, scalar_t* dx, float* dw,
                   const scalar_t* dy, const scalar_t* x, const scalar_t* w,
                   int64_t M, int64_t N, int64_t K, bool accum_dw,
                   cudaStream_t stream) {
    if (dx != nullptr) {
        lt_matmul(ctx, CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, w, K, dy, N, dx, K, kDataType, 0.0f, stream);
    }
    if (dw != nullptr) {
        // Weight grads stay FP32: BF16 inputs with a 32F accumulator and a 32F
        // output is native on SM 80+, and vocab-sized grads need the range.
        float beta = accum_dw ? 1.0f : 0.0f;
        lt_matmul(ctx, CUBLAS_OP_N, CUBLAS_OP_T, K, N, M, x, K, dy, N, dw, K, CUDA_R_32F, beta, stream);
    }
}

} // namespace aphelion