#pragma once

#include "blackwell/common.hpp"
#include <cublasLt.h>
#include <cstdint>
#include <unordered_map>

namespace blackwell {

// Unified Blackwell GEMM + Decode GEMV engine:
// - Compute-bound (Prefill / Vision): cuBLASLt BF16 and Blackwell Native OCP MXFP8 (VEC32_UE8M0)
// - Memory-bound Decode & Speculative Verify (M = 1..8):
//     64-bit/128-bit vectorized warp GEMV (reads MXFP8 weights ONCE from HBM at 1.03 B/param
//     and reuses across M tokens with ZERO activation quantization!)
class GemmEngine {
public:
    explicit GemmEngine(size_t workspace_bytes = 32 * 1024 * 1024);
    ~GemmEngine();

    GemmEngine(const GemmEngine&)            = delete;
    GemmEngine& operator=(const GemmEngine&) = delete;

    // C[M, N] = A[M, K] @ B[N, K]^T (+ optional rowwise bias[N])
    void gemm_bf16_nt(
        const bf16*  A,
        const bf16*  B,
        bf16*        C,
        int32_t      M,
        int32_t      N,
        int32_t      K,
        cudaStream_t stream,
        const bf16*  bias = nullptr) const;

    // C_f32[M, N] = A[M, K] @ B[N, K]^T (e.g. LM head logits in FP32)
    void gemm_bf16_nt_f32out(
        const bf16*  A,
        const bf16*  B,
        float*       C_f32,
        int32_t      M,
        int32_t      N,
        int32_t      K,
        cudaStream_t stream) const;

    // Blackwell Native MXFP8 (VEC32_UE8M0): C[M, N] = A_fp8[M, K] @ B_fp8[N, K]^T (+ optional bias[N])
    void gemm_mxfp8_nt(
        const fp8_e4m3* A,
        const uint8_t*  A_sf,
        const fp8_e4m3* B,
        const uint8_t*  B_sf,
        bf16*           C,
        int32_t         M,
        int32_t         N,
        int32_t         K,
        cudaStream_t    stream,
        const bf16*     bias = nullptr) const;

    // Vectorized Blackwell W8A16 Decode GEMV (M = 1..8, BF16 output)
    void gemv_mxfp8_w8a16(
        const bf16*        A,     // [M, K] BF16 activations
        const MxFp8Weight& W,     // [N, K] MXFP8 weights + swizzled UE8M0 sf
        bf16*              C,     // [M, N] BF16 output
        int32_t            M,     // 1..8
        int32_t            N,
        int32_t            K,
        cudaStream_t       stream,
        const bf16*        bias = nullptr) const;

    // Vectorized Blackwell W8A16 Decode GEMV (M = 1..8, FP32 output — ideal for vocab LM head)
    void gemv_mxfp8_w8a16_f32out(
        const bf16*        A,     // [M, K] BF16 activations
        const MxFp8Weight& W,     // [N, K] MXFP8 weights + swizzled UE8M0 sf
        float*             C_f32, // [M, N] FP32 logits output
        int32_t            M,     // 1..8
        int32_t            N,
        int32_t            K,
        cudaStream_t       stream) const;

    // Blackwell Native NVFP4 (CUDA_R_4F_E2M1 + VEC16_UE4M3):
    // C[M, N] = alpha * (A_fp4[M, K] @ B_fp4[N, K]^T) (+ optional bias[N])
    // If alpha_dev != nullptr, reads device FP32 alpha=alpha_dev[0], beta=alpha_dev[1]; else uses alpha_host.
    void gemm_nvfp4_nt(
        const uint8_t* A_fp4,
        const uint8_t* A_sf,
        const uint8_t* B_fp4,
        const uint8_t* B_sf,
        bf16*          C,
        int32_t        M,
        int32_t        N,
        int32_t        K,
        float          alpha_host,
        cudaStream_t   stream,
        const float*   alpha_dev = nullptr,
        const bf16*    bias = nullptr) const;

    // 128-bit uint4 Blackwell W4A16 NVFP4 Decode GEMV (32 FP4 weights/thread = 1024 K/iter, M = 1..8)
    void gemv_nvfp4_w4a16(
        const bf16*        A,     // [M, K] BF16 activations
        const NvFp4Weight& W,     // [N, K/2] NVFP4 weights + swizzled UE4M3 sf + global_scale
        bf16*              C,     // [M, N] BF16 output
        int32_t            M,     // 1..8
        int32_t            N,
        int32_t            K,
        cudaStream_t       stream,
        const bf16*        bias = nullptr) const;

    void gemv_nvfp4_w4a16_f32out(
        const bf16*        A,
        const NvFp4Weight& W,
        float*             C_f32,
        int32_t            M,
        int32_t            N,
        int32_t            K,
        cudaStream_t       stream) const;

private:
    struct Key {
        int32_t kind; // 0=bf16->bf16, 1=bf16->f32, 2=mxfp8->bf16
        int32_t M, N, K;
        bool operator==(const Key& o) const noexcept {
            return kind == o.kind && M == o.M && N == o.N && K == o.K;
        }
    };
    struct KeyHash {
        size_t operator()(const Key& k) const noexcept {
            uint64_t h = (static_cast<uint64_t>(k.kind) << 60) ^
                         (static_cast<uint64_t>(k.M) << 40) ^
                         (static_cast<uint64_t>(k.N) << 20) ^
                         static_cast<uint64_t>(k.K);
            h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33;
            return static_cast<size_t>(h);
        }
    };
    struct Plan {
        cublasLtMatmulDesc_t   op_desc  = nullptr;
        cublasLtMatrixLayout_t a_desc   = nullptr;
        cublasLtMatrixLayout_t b_desc   = nullptr;
        cublasLtMatrixLayout_t c_desc   = nullptr;
        cublasLtMatmulAlgo_t   algo{};
        bool                   has_algo = false;
    };

    const Plan& get_plan(int32_t kind, int32_t M, int32_t N, int32_t K) const;

    cublasLtHandle_t handle_          = nullptr;
    void*            workspace_       = nullptr;
    size_t           workspace_bytes_ = 0;
    mutable std::unordered_map<Key, Plan, KeyHash> cache_;
};

} // namespace blackwell
