#include "blackwell/gemm.hpp"
#include "blackwell/mxfp8.hpp"

#include <cstdio>
#include <stdexcept>

namespace blackwell {

namespace {

inline void cublas_check(cublasStatus_t st, const char* msg) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), "cuBLASLt error %d in %s", static_cast<int>(st), msg);
        throw std::runtime_error(buf);
    }
}

// Vectorized 2D rowwise bias add (4 BF16s/thread via uint2 + __hadd2, zero modulo!)
__global__ void add_bias_rowwise_vec4_kernel(
    bf16*       __restrict__ y,
    const bf16* __restrict__ bias,
    int32_t                  rows,
    int32_t                  cols) {
    const int32_t col = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    const int32_t row = blockIdx.y;
    if (row >= rows || col >= cols) return;
    const int64_t off = static_cast<int64_t>(row) * cols + col;
    const uint2 ry = *reinterpret_cast<const uint2*>(y + off);
    const uint2 rb = __ldg(reinterpret_cast<const uint2*>(bias + col));
    const __nv_bfloat162* yp = reinterpret_cast<const __nv_bfloat162*>(&ry);
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&rb);
    __nv_bfloat162 o0 = __hadd2(yp[0], bp[0]);
    __nv_bfloat162 o1 = __hadd2(yp[1], bp[1]);
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&o0);
    out.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(y + off) = out;
}

__global__ void add_bias_rowwise_scalar_kernel(
    bf16*       __restrict__ y,
    const bf16* __restrict__ bias,
    int32_t                  rows,
    int32_t                  cols) {
    const int32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t row = blockIdx.y;
    if (row >= rows || col >= cols) return;
    const int64_t idx = static_cast<int64_t>(row) * cols + col;
    y[idx] = __float2bfloat16_rn(__bfloat162float(y[idx]) + __bfloat162float(bias[col]));
}

inline void launch_add_bias_rowwise(bf16* y, const bf16* bias, int32_t rows, int32_t cols, cudaStream_t stream) {
    if ((cols & 3) == 0) {
        dim3 grid(((cols / 4) + 255) / 256, rows);
        add_bias_rowwise_vec4_kernel<<<grid, 256, 0, stream>>>(y, bias, rows, cols);
    } else {
        dim3 grid((cols + 255) / 256, rows);
        add_bias_rowwise_scalar_kernel<<<grid, 256, 0, stream>>>(y, bias, rows, cols);
    }
    BK_CUDA_CHECK(cudaGetLastError());
}

// 64-bit weight + 128-bit activation vectorized Blackwell W8A16 Decode GEMV.
// 1 Warp = 1 Output Row, 4 Warps/Block = 4 Output Rows, 4 threads per 32-elem MXFP8 block = 256 K/iter.
template <int kM, bool kF32Out>
__global__ void gemv_mxfp8_w8a16_kernel(
    const bf16*     __restrict__ A,
    const fp8_e4m3* __restrict__ W,
    const uint8_t*  __restrict__ W_sf,
    const bf16*     __restrict__ bias,
    bf16*           __restrict__ C_bf16,
    float*          __restrict__ C_f32,
    int32_t                      N,
    int32_t                      K) {

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid;
    if (row >= N) return;

    const int kb_lane = lane >> 2;
    const int k_tiles = ((K / 32) + 3) / 4;

    const fp8_e4m3* w_row = W + static_cast<int64_t>(row) * K;
    float acc[kM];
    #pragma unroll
    for (int m = 0; m < kM; ++m) acc[m] = 0.0f;

    for (int k_base = 0; k_base < K; k_base += 256) {
        const int col = k_base + lane * 8;
        if (col < K) {
            const int kb = (k_base >> 5) + kb_lane;
            const float w_scale = mxfp8_ue8m0_to_scale(__ldg(W_sf + mxfp8_sf_offset(row, kb, k_tiles)));

            const uint2 w8 = __ldg(reinterpret_cast<const uint2*>(w_row + col));
            __nv_fp8x2_e4m3 p0, p1, p2, p3;
            p0.__x = static_cast<uint16_t>(w8.x & 0xFFFFu);
            p1.__x = static_cast<uint16_t>(w8.x >> 16);
            p2.__x = static_cast<uint16_t>(w8.y & 0xFFFFu);
            p3.__x = static_cast<uint16_t>(w8.y >> 16);
            const float2 wf0 = static_cast<float2>(p0);
            const float2 wf1 = static_cast<float2>(p1);
            const float2 wf2 = static_cast<float2>(p2);
            const float2 wf3 = static_cast<float2>(p3);
            const float w0 = wf0.x * w_scale, w1 = wf0.y * w_scale;
            const float w2 = wf1.x * w_scale, w3 = wf1.y * w_scale;
            const float w4 = wf2.x * w_scale, w5 = wf2.y * w_scale;
            const float w6 = wf3.x * w_scale, w7 = wf3.y * w_scale;

            #pragma unroll
            for (int m = 0; m < kM; ++m) {
                const uint4 raw_a = __ldg(reinterpret_cast<const uint4*>(A + static_cast<int64_t>(m) * K + col));
                const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&raw_a);
                const float2 a01 = __bfloat1622float2(ap[0]);
                const float2 a23 = __bfloat1622float2(ap[1]);
                const float2 a45 = __bfloat1622float2(ap[2]);
                const float2 a67 = __bfloat1622float2(ap[3]);
                acc[m] = fmaf(a01.x, w0, acc[m]);
                acc[m] = fmaf(a01.y, w1, acc[m]);
                acc[m] = fmaf(a23.x, w2, acc[m]);
                acc[m] = fmaf(a23.y, w3, acc[m]);
                acc[m] = fmaf(a45.x, w4, acc[m]);
                acc[m] = fmaf(a45.y, w5, acc[m]);
                acc[m] = fmaf(a67.x, w6, acc[m]);
                acc[m] = fmaf(a67.y, w7, acc[m]);
            }
        }
    }

    const float b_val = (bias != nullptr) ? __bfloat162float(bias[row]) : 0.0f;
    #pragma unroll
    for (int m = 0; m < kM; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, off);
        }
        if (lane == 0) {
            const int64_t out_idx = static_cast<int64_t>(m) * N + row;
            if constexpr (kF32Out) C_f32[out_idx]  = v + b_val;
            else                   C_bf16[out_idx] = __float2bfloat16_rn(v + b_val);
        }
    }
}

template <int kM>
__global__ void gemv_bf16_kernel(
    const bf16* __restrict__ A,
    const bf16* __restrict__ W,
    const bf16* __restrict__ bias,
    bf16*       __restrict__ C_bf16,
    float*      __restrict__ C_f32,
    int32_t                  N,
    int32_t                  K) {

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid;
    if (row >= N) return;

    const bf16* w_row = W + static_cast<int64_t>(row) * K;
    float acc[kM];
    #pragma unroll
    for (int m = 0; m < kM; ++m) acc[m] = 0.0f;

    for (int col = lane * 4; col < K; col += 128) {
        const uint2 raw_w = __ldg(reinterpret_cast<const uint2*>(w_row + col));
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&raw_w);
        const float2 w01 = __bfloat1622float2(wp[0]);
        const float2 w23 = __bfloat1622float2(wp[1]);

        #pragma unroll
        for (int m = 0; m < kM; ++m) {
            const uint2 raw_a = __ldg(reinterpret_cast<const uint2*>(A + static_cast<int64_t>(m) * K + col));
            const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&raw_a);
            const float2 a01 = __bfloat1622float2(ap[0]);
            const float2 a23 = __bfloat1622float2(ap[1]);
            acc[m] = fmaf(a01.x, w01.x, acc[m]);
            acc[m] = fmaf(a01.y, w01.y, acc[m]);
            acc[m] = fmaf(a23.x, w23.x, acc[m]);
            acc[m] = fmaf(a23.y, w23.y, acc[m]);
        }
    }

    const float b_val = (bias != nullptr) ? __bfloat162float(bias[row]) : 0.0f;
    #pragma unroll
    for (int m = 0; m < kM; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, off);
        }
        if (lane == 0) {
            const int64_t out_idx = static_cast<int64_t>(m) * N + row;
            if (C_f32 != nullptr) C_f32[out_idx]  = v + b_val;
            else                  C_bf16[out_idx] = __float2bfloat16_rn(v + b_val);
        }
    }
}

} // namespace

GemmEngine::GemmEngine(size_t workspace_bytes) : workspace_bytes_(workspace_bytes) {
    cublas_check(cublasLtCreate(&handle_), "cublasLtCreate");
    BK_CUDA_CHECK(cudaMalloc(&workspace_, workspace_bytes_));
}

GemmEngine::~GemmEngine() {
    for (auto& kv : cache_) {
        if (kv.second.op_desc) cublasLtMatmulDescDestroy(kv.second.op_desc);
        if (kv.second.a_desc)  cublasLtMatrixLayoutDestroy(kv.second.a_desc);
        if (kv.second.b_desc)  cublasLtMatrixLayoutDestroy(kv.second.b_desc);
        if (kv.second.c_desc)  cublasLtMatrixLayoutDestroy(kv.second.c_desc);
    }
    if (workspace_) cudaFree(workspace_);
    if (handle_)    cublasLtDestroy(handle_);
}

const GemmEngine::Plan& GemmEngine::get_plan(int32_t kind, int32_t M, int32_t N, int32_t K) const {
    const Key key{kind, M, N, K};
    auto it = cache_.find(key);
    if (it != cache_.end()) return it->second;

    Plan p;
    cublas_check(cublasLtMatmulDescCreate(&p.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), "MatmulDescCreate");
    cublasOperation_t op_t = CUBLAS_OP_T;
    cublasOperation_t op_n = CUBLAS_OP_N;
    cublas_check(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)), "TRANSA");
    cublas_check(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)), "TRANSB");

    // kind: 0=BF16, 1=BF16->FP32, 2=MXFP8, 3=MXFP8+EPILOGUE_BIAS, 4=BF16+EPILOGUE_BIAS
    const bool has_bias = (kind == 3 || kind == 4);
    const bool is_mxfp8 = (kind == 2 || kind == 3);
    const cudaDataType_t in_t  = is_mxfp8 ? CUDA_R_8F_E4M3 : CUDA_R_16BF;
    const cudaDataType_t out_t = (kind == 1) ? CUDA_R_32F : CUDA_R_16BF;

    if (is_mxfp8) {
        cublasLtMatmulMatrixScale_t mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        cublas_check(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode)), "A_SCALE_MODE");
        cublas_check(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode)), "B_SCALE_MODE");
    }
    if (has_bias) {
        cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_BIAS;
        cudaDataType_t bias_t = CUDA_R_16BF;
        cublas_check(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep)), "EPILOGUE_BIAS");
        cublas_check(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_t, sizeof(bias_t)), "BIAS_TYPE");
    }

    cublas_check(cublasLtMatrixLayoutCreate(&p.a_desc, in_t,  K, N, K), "a_desc");
    cublas_check(cublasLtMatrixLayoutCreate(&p.b_desc, in_t,  K, M, K), "b_desc");
    cublas_check(cublasLtMatrixLayoutCreate(&p.c_desc, out_t, N, M, N), "c_desc");

    cublasLtMatmulPreference_t pref = nullptr;
    cublas_check(cublasLtMatmulPreferenceCreate(&pref), "PrefCreate");
    cublas_check(cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes_, sizeof(workspace_bytes_)), "PrefWS");

    cublasLtMatmulHeuristicResult_t heur{};
    int returned = 0;
    cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
        handle_, p.op_desc, p.a_desc, p.b_desc, p.c_desc, p.c_desc, pref, 1, &heur, &returned);
    cublasLtMatmulPreferenceDestroy(pref);

    if (st == CUBLAS_STATUS_SUCCESS && returned > 0) {
        p.algo     = heur.algo;
        p.has_algo = true;
    }

    auto [ins, _] = cache_.emplace(key, p);
    return ins->second;
}

void GemmEngine::gemm_bf16_nt(
    const bf16* A, const bf16* B, bf16* C,
    int32_t M, int32_t N, int32_t K, cudaStream_t stream, const bf16* bias) const {
    if (M <= 0 || N <= 0 || K <= 0) return;

    if (M <= 4 && (K % 4) == 0) {
        const int grid = (N + 3) / 4;
        if      (M == 1) gemv_bf16_kernel<1><<<grid, 128, 0, stream>>>(A, B, bias, C, nullptr, N, K);
        else if (M == 2) gemv_bf16_kernel<2><<<grid, 128, 0, stream>>>(A, B, bias, C, nullptr, N, K);
        else if (M == 3) gemv_bf16_kernel<3><<<grid, 128, 0, stream>>>(A, B, bias, C, nullptr, N, K);
        else             gemv_bf16_kernel<4><<<grid, 128, 0, stream>>>(A, B, bias, C, nullptr, N, K);
        BK_CUDA_CHECK(cudaGetLastError());
        return;
    }

    const float alpha = 1.0f, beta = 0.0f;
    if (bias != nullptr) {
        const Plan& pb = get_plan(4, M, N, K);
        if (pb.has_algo) {
            cublas_check(cublasLtMatmulDescSetAttribute(
                pb.op_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)), "BIAS_PTR");
            cublas_check(cublasLtMatmul(
                handle_, pb.op_desc, &alpha,
                B, pb.a_desc, A, pb.b_desc, &beta,
                C, pb.c_desc, C, pb.c_desc,
                &pb.algo, workspace_, workspace_bytes_, stream), "gemm_bf16_nt_bias");
            return;
        }
    }

    const Plan& p = get_plan(0, M, N, K);
    cublas_check(cublasLtMatmul(
        handle_, p.op_desc, &alpha,
        B, p.a_desc, A, p.b_desc, &beta,
        C, p.c_desc, C, p.c_desc,
        p.has_algo ? &p.algo : nullptr, workspace_, workspace_bytes_, stream), "gemm_bf16_nt");

    if (bias != nullptr) {
        launch_add_bias_rowwise(C, bias, M, N, stream);
    }
}

void GemmEngine::gemm_bf16_nt_f32out(
    const bf16* A, const bf16* B, float* C_f32,
    int32_t M, int32_t N, int32_t K, cudaStream_t stream) const {
    if (M <= 0 || N <= 0 || K <= 0) return;

    if (M <= 4 && (K % 4) == 0) {
        const int grid = (N + 3) / 4;
        if      (M == 1) gemv_bf16_kernel<1><<<grid, 128, 0, stream>>>(A, B, nullptr, nullptr, C_f32, N, K);
        else if (M == 2) gemv_bf16_kernel<2><<<grid, 128, 0, stream>>>(A, B, nullptr, nullptr, C_f32, N, K);
        else if (M == 3) gemv_bf16_kernel<3><<<grid, 128, 0, stream>>>(A, B, nullptr, nullptr, C_f32, N, K);
        else             gemv_bf16_kernel<4><<<grid, 128, 0, stream>>>(A, B, nullptr, nullptr, C_f32, N, K);
        BK_CUDA_CHECK(cudaGetLastError());
        return;
    }

    const Plan& p = get_plan(1, M, N, K);
    const float alpha = 1.0f, beta = 0.0f;
    cublas_check(cublasLtMatmul(
        handle_, p.op_desc, &alpha,
        B, p.a_desc, A, p.b_desc, &beta,
        C_f32, p.c_desc, C_f32, p.c_desc,
        p.has_algo ? &p.algo : nullptr, workspace_, workspace_bytes_, stream), "gemm_bf16_nt_f32out");
}

void GemmEngine::gemm_mxfp8_nt(
    const fp8_e4m3* A, const uint8_t* A_sf,
    const fp8_e4m3* B, const uint8_t* B_sf,
    bf16* C, int32_t M, int32_t N, int32_t K, cudaStream_t stream, const bf16* bias) const {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const float alpha = 1.0f, beta = 0.0f;
    if (bias != nullptr) {
        const Plan& pb = get_plan(3, M, N, K);
        if (pb.has_algo) {
            cublas_check(cublasLtMatmulDescSetAttribute(
                pb.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &B_sf, sizeof(B_sf)), "A_SCALE_PTR");
            cublas_check(cublasLtMatmulDescSetAttribute(
                pb.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &A_sf, sizeof(A_sf)), "B_SCALE_PTR");
            cublas_check(cublasLtMatmulDescSetAttribute(
                pb.op_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)), "BIAS_PTR");
            cublas_check(cublasLtMatmul(
                handle_, pb.op_desc, &alpha,
                B, pb.a_desc, A, pb.b_desc, &beta,
                C, pb.c_desc, C, pb.c_desc,
                &pb.algo, workspace_, workspace_bytes_, stream), "gemm_mxfp8_nt_bias");
            return;
        }
    }

    const Plan& p = get_plan(2, M, N, K);
    cublas_check(cublasLtMatmulDescSetAttribute(
        p.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &B_sf, sizeof(B_sf)), "A_SCALE_PTR");
    cublas_check(cublasLtMatmulDescSetAttribute(
        p.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &A_sf, sizeof(A_sf)), "B_SCALE_PTR");

    cublas_check(cublasLtMatmul(
        handle_, p.op_desc, &alpha,
        B, p.a_desc, A, p.b_desc, &beta,
        C, p.c_desc, C, p.c_desc,
        p.has_algo ? &p.algo : nullptr, workspace_, workspace_bytes_, stream), "gemm_mxfp8_nt");

    if (bias != nullptr) {
        launch_add_bias_rowwise(C, bias, M, N, stream);
    }
}

void GemmEngine::gemv_mxfp8_w8a16(
    const bf16* A, const MxFp8Weight& W, bf16* C,
    int32_t M, int32_t N, int32_t K, cudaStream_t stream, const bf16* bias) const {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const int grid = (N + 3) / 4;
    if      (M == 1) gemv_mxfp8_w8a16_kernel<1, false><<<grid, 128, 0, stream>>>(A, W.data, W.sf, bias, C, nullptr, N, K);
    else if (M == 2) gemv_mxfp8_w8a16_kernel<2, false><<<grid, 128, 0, stream>>>(A, W.data, W.sf, bias, C, nullptr, N, K);
    else if (M == 3) gemv_mxfp8_w8a16_kernel<3, false><<<grid, 128, 0, stream>>>(A, W.data, W.sf, bias, C, nullptr, N, K);
    else if (M == 4) gemv_mxfp8_w8a16_kernel<4, false><<<grid, 128, 0, stream>>>(A, W.data, W.sf, bias, C, nullptr, N, K);
    else if (M == 5) gemv_mxfp8_w8a16_kernel<5, false><<<grid, 128, 0, stream>>>(A, W.data, W.sf, bias, C, nullptr, N, K);
    else if (M == 6) gemv_mxfp8_w8a16_kernel<6, false><<<grid, 128, 0, stream>>>(A, W.data, W.sf, bias, C, nullptr, N, K);
    else if (M == 7) gemv_mxfp8_w8a16_kernel<7, false><<<grid, 128, 0, stream>>>(A, W.data, W.sf, bias, C, nullptr, N, K);
    else if (M == 8) gemv_mxfp8_w8a16_kernel<8, false><<<grid, 128, 0, stream>>>(A, W.data, W.sf, bias, C, nullptr, N, K);
    else throw std::invalid_argument("gemv_mxfp8_w8a16 supports M in 1..8");
    BK_CUDA_CHECK(cudaGetLastError());
}

void GemmEngine::gemv_mxfp8_w8a16_f32out(
    const bf16* A, const MxFp8Weight& W, float* C_f32,
    int32_t M, int32_t N, int32_t K, cudaStream_t stream) const {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const int grid = (N + 3) / 4;
    if      (M == 1) gemv_mxfp8_w8a16_kernel<1, true><<<grid, 128, 0, stream>>>(A, W.data, W.sf, nullptr, nullptr, C_f32, N, K);
    else if (M == 2) gemv_mxfp8_w8a16_kernel<2, true><<<grid, 128, 0, stream>>>(A, W.data, W.sf, nullptr, nullptr, C_f32, N, K);
    else if (M == 3) gemv_mxfp8_w8a16_kernel<3, true><<<grid, 128, 0, stream>>>(A, W.data, W.sf, nullptr, nullptr, C_f32, N, K);
    else if (M == 4) gemv_mxfp8_w8a16_kernel<4, true><<<grid, 128, 0, stream>>>(A, W.data, W.sf, nullptr, nullptr, C_f32, N, K);
    else if (M == 5) gemv_mxfp8_w8a16_kernel<5, true><<<grid, 128, 0, stream>>>(A, W.data, W.sf, nullptr, nullptr, C_f32, N, K);
    else if (M == 6) gemv_mxfp8_w8a16_kernel<6, true><<<grid, 128, 0, stream>>>(A, W.data, W.sf, nullptr, nullptr, C_f32, N, K);
    else if (M == 7) gemv_mxfp8_w8a16_kernel<7, true><<<grid, 128, 0, stream>>>(A, W.data, W.sf, nullptr, nullptr, C_f32, N, K);
    else if (M == 8) gemv_mxfp8_w8a16_kernel<8, true><<<grid, 128, 0, stream>>>(A, W.data, W.sf, nullptr, nullptr, C_f32, N, K);
    else throw std::invalid_argument("gemv_mxfp8_w8a16_f32out supports M in 1..8");
    BK_CUDA_CHECK(cudaGetLastError());
}

} // namespace blackwell
