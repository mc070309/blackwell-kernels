#include "blackwell/gemm.hpp"
#include "blackwell/mxfp8.hpp"
#include "blackwell/nvfp4.hpp"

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

// 128-bit uint4 W4A16 Blackwell NVFP4 Decode GEMV (32 FP4 weights/thread = 1024 K/iter, 16-bit dual UE4M3 scale load)
template <int kM, bool kF32Out>
__global__ void gemv_nvfp4_w4a16_vec32_kernel(
    const bf16*    __restrict__ A,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ W_sf,
    float                       w_global_scale,
    const bf16*    __restrict__ bias,
    bf16*          __restrict__ C_bf16,
    float*         __restrict__ C_f32,
    int32_t                     N,
    int32_t                     K) {

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid;
    if (row >= N) return;

    const int k_tiles = ((K / 16) + 3) / 4;
    const uint8_t* w_row = W + static_cast<int64_t>(row) * (K >> 1);

    float acc[kM];
    #pragma unroll
    for (int m = 0; m < kM; ++m) acc[m] = 0.0f;

    for (int k_base = 0; k_base < K; k_base += 1024) {
        const int col = k_base + lane * 32;
        if (col < K) {
            const int kb0 = (k_base >> 4) + lane * 2;
            const size_t sf_off = nvfp4_sf_offset(row, kb0, k_tiles);
            const uint16_t sf_pair = __ldg(reinterpret_cast<const uint16_t*>(W_sf + sf_off));
            const float sf0 = nvfp4_ue4m3_to_float(static_cast<uint8_t>(sf_pair & 0xFFu));
            const float sf1 = nvfp4_ue4m3_to_float(static_cast<uint8_t>(sf_pair >> 8));

            const uint4 w32 = __ldg(reinterpret_cast<const uint4*>(w_row + (col >> 1)));
            const uint32_t ws[4] = {w32.x, w32.y, w32.z, w32.w};

            // Process 8 FP4 weights (1 uint32_t = 4 float2s = only 8 live regs, ZERO spill!) across all kM tokens
            #pragma unroll
            for (int widx = 0; widx < 4; ++widx) {
                const float sf = (widx < 2) ? sf0 : sf1;
                const uint32_t word = ws[widx];
                const float2 t0 = unpack_e2m1x2_f2(static_cast<uint8_t>((word >>  0) & 0xFFu));
                const float2 t1 = unpack_e2m1x2_f2(static_cast<uint8_t>((word >>  8) & 0xFFu));
                const float2 t2 = unpack_e2m1x2_f2(static_cast<uint8_t>((word >> 16) & 0xFFu));
                const float2 t3 = unpack_e2m1x2_f2(static_cast<uint8_t>((word >> 24) & 0xFFu));
                const float w0 = t0.x * sf, w1 = t0.y * sf;
                const float w2 = t1.x * sf, w3 = t1.y * sf;
                const float w4 = t2.x * sf, w5 = t2.y * sf;
                const float w6 = t3.x * sf, w7 = t3.y * sf;

                #pragma unroll
                for (int m = 0; m < kM; ++m) {
                    const uint4 ra = __ldg(reinterpret_cast<const uint4*>(A + static_cast<int64_t>(m) * K + col + widx * 8));
                    const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&ra);
                    const float2 a0 = __bfloat1622float2(ap[0]);
                    const float2 a1 = __bfloat1622float2(ap[1]);
                    const float2 a2 = __bfloat1622float2(ap[2]);
                    const float2 a3 = __bfloat1622float2(ap[3]);
                    acc[m] = fmaf(a0.x, w0, fmaf(a0.y, w1, fmaf(a1.x, w2, fmaf(a1.y, w3, acc[m]))));
                    acc[m] = fmaf(a2.x, w4, fmaf(a2.y, w5, fmaf(a3.x, w6, fmaf(a3.y, w7, acc[m]))));
                }
            }
        }
    }

    const float b_val = (bias != nullptr) ? __bfloat162float(bias[row]) : 0.0f;
    #pragma unroll
    for (int m = 0; m < kM; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) {
            const float out_v = fmaf(v, w_global_scale, b_val);
            const int64_t out_idx = static_cast<int64_t>(m) * N + row;
            if constexpr (kF32Out) C_f32[out_idx]  = out_v;
            else                   C_bf16[out_idx] = __float2bfloat16_rn(out_v);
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

    // kind: 0=BF16, 1=BF16->FP32, 2=MXFP8, 3=MXFP8+BIAS, 4=BF16+BIAS, 5=NVFP4(host alpha), 6=NVFP4(dev alpha)
    const bool has_bias = (kind == 3 || kind == 4);
    const bool is_mxfp8 = (kind == 2 || kind == 3);
    const bool is_nvfp4 = (kind == 5 || kind == 6);
    const cudaDataType_t in_t  = is_nvfp4 ? CUDA_R_4F_E2M1 : (is_mxfp8 ? CUDA_R_8F_E4M3 : CUDA_R_16BF);
    const cudaDataType_t out_t = (kind == 1) ? CUDA_R_32F : CUDA_R_16BF;

    if (is_mxfp8 || is_nvfp4) {
        cublasLtMatmulMatrixScale_t mode = is_nvfp4
            ? CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3
            : CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        cublas_check(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode)), "A_SCALE_MODE");
        cublas_check(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode)), "B_SCALE_MODE");
    }
    if (kind == 6) {
        cublasLtPointerMode_t pm = CUBLASLT_POINTER_MODE_DEVICE;
        cublas_check(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pm, sizeof(pm)), "PTR_MODE");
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

void GemmEngine::gemm_nvfp4_nt(
    const uint8_t* A_fp4, const uint8_t* A_sf,
    const uint8_t* B_fp4, const uint8_t* B_sf,
    bf16* C, int32_t M, int32_t N, int32_t K,
    float alpha_host, cudaStream_t stream,
    const float* alpha_dev, const bf16* bias) const {
    if (M <= 0 || N <= 0 || K <= 0) return;

    const int32_t kind = (alpha_dev != nullptr) ? 6 : 5;
    const Plan& p = get_plan(kind, M, N, K);
    cublas_check(cublasLtMatmulDescSetAttribute(
        p.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &B_sf, sizeof(B_sf)), "NVFP4_A_SCALE_PTR");
    cublas_check(cublasLtMatmulDescSetAttribute(
        p.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &A_sf, sizeof(A_sf)), "NVFP4_B_SCALE_PTR");

    const float beta_host = 0.0f;
    const void* p_alpha = (alpha_dev != nullptr) ? static_cast<const void*>(alpha_dev)     : static_cast<const void*>(&alpha_host);
    const void* p_beta  = (alpha_dev != nullptr) ? static_cast<const void*>(alpha_dev + 1) : static_cast<const void*>(&beta_host);

    cublas_check(cublasLtMatmul(
        handle_, p.op_desc, p_alpha,
        B_fp4, p.a_desc, A_fp4, p.b_desc, p_beta,
        C, p.c_desc, C, p.c_desc,
        p.has_algo ? &p.algo : nullptr, workspace_, workspace_bytes_, stream), "gemm_nvfp4_nt");

    if (bias != nullptr) {
        launch_add_bias_rowwise(C, bias, M, N, stream);
    }
}

void GemmEngine::gemv_nvfp4_w4a16(
    const bf16* A, const NvFp4Weight& W, bf16* C,
    int32_t M, int32_t N, int32_t K, cudaStream_t stream, const bf16* bias) const {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const int grid = (N + 3) / 4;
    if      (M == 1) gemv_nvfp4_w4a16_vec32_kernel<1, false><<<grid, 128, 0, stream>>>(A, W.data, W.sf, W.global_scale, bias, C, nullptr, N, K);
    else if (M == 2) gemv_nvfp4_w4a16_vec32_kernel<2, false><<<grid, 128, 0, stream>>>(A, W.data, W.sf, W.global_scale, bias, C, nullptr, N, K);
    else if (M == 3) gemv_nvfp4_w4a16_vec32_kernel<3, false><<<grid, 128, 0, stream>>>(A, W.data, W.sf, W.global_scale, bias, C, nullptr, N, K);
    else if (M == 4) gemv_nvfp4_w4a16_vec32_kernel<4, false><<<grid, 128, 0, stream>>>(A, W.data, W.sf, W.global_scale, bias, C, nullptr, N, K);
    else if (M == 5) gemv_nvfp4_w4a16_vec32_kernel<5, false><<<grid, 128, 0, stream>>>(A, W.data, W.sf, W.global_scale, bias, C, nullptr, N, K);
    else if (M == 6) gemv_nvfp4_w4a16_vec32_kernel<6, false><<<grid, 128, 0, stream>>>(A, W.data, W.sf, W.global_scale, bias, C, nullptr, N, K);
    else if (M == 7) gemv_nvfp4_w4a16_vec32_kernel<7, false><<<grid, 128, 0, stream>>>(A, W.data, W.sf, W.global_scale, bias, C, nullptr, N, K);
    else if (M == 8) gemv_nvfp4_w4a16_vec32_kernel<8, false><<<grid, 128, 0, stream>>>(A, W.data, W.sf, W.global_scale, bias, C, nullptr, N, K);
    else throw std::invalid_argument("gemv_nvfp4_w4a16 supports M in 1..8");
    BK_CUDA_CHECK(cudaGetLastError());
}

void GemmEngine::gemv_nvfp4_w4a16_f32out(
    const bf16* A, const NvFp4Weight& W, float* C_f32,
    int32_t M, int32_t N, int32_t K, cudaStream_t stream) const {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const int grid = (N + 3) / 4;
    if      (M == 1) gemv_nvfp4_w4a16_vec32_kernel<1, true><<<grid, 128, 0, stream>>>(A, W.data, W.sf, W.global_scale, nullptr, nullptr, C_f32, N, K);
    else if (M == 2) gemv_nvfp4_w4a16_vec32_kernel<2, true><<<grid, 128, 0, stream>>>(A, W.data, W.sf, W.global_scale, nullptr, nullptr, C_f32, N, K);
    else if (M == 3) gemv_nvfp4_w4a16_vec32_kernel<3, true><<<grid, 128, 0, stream>>>(A, W.data, W.sf, W.global_scale, nullptr, nullptr, C_f32, N, K);
    else if (M == 4) gemv_nvfp4_w4a16_vec32_kernel<4, true><<<grid, 128, 0, stream>>>(A, W.data, W.sf, W.global_scale, nullptr, nullptr, C_f32, N, K);
    else if (M == 5) gemv_nvfp4_w4a16_vec32_kernel<5, true><<<grid, 128, 0, stream>>>(A, W.data, W.sf, W.global_scale, nullptr, nullptr, C_f32, N, K);
    else if (M == 6) gemv_nvfp4_w4a16_vec32_kernel<6, true><<<grid, 128, 0, stream>>>(A, W.data, W.sf, W.global_scale, nullptr, nullptr, C_f32, N, K);
    else if (M == 7) gemv_nvfp4_w4a16_vec32_kernel<7, true><<<grid, 128, 0, stream>>>(A, W.data, W.sf, W.global_scale, nullptr, nullptr, C_f32, N, K);
    else if (M == 8) gemv_nvfp4_w4a16_vec32_kernel<8, true><<<grid, 128, 0, stream>>>(A, W.data, W.sf, W.global_scale, nullptr, nullptr, C_f32, N, K);
    else throw std::invalid_argument("gemv_nvfp4_w4a16_f32out supports M in 1..8");
    BK_CUDA_CHECK(cudaGetLastError());
}

} // namespace blackwell
