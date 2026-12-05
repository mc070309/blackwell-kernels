#include "blackwell/activation.hpp"
#include "blackwell/arena.hpp"
#include "blackwell/attention.hpp"
#include "blackwell/common.hpp"
#include "blackwell/gemm.hpp"
#include "blackwell/mxfp8.hpp"
#include "blackwell/nvfp4.hpp"
#include "blackwell/norm.hpp"
#include "blackwell/rope.hpp"
#include "blackwell/sampling.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace blackwell;

namespace {

std::vector<bf16> rand_bf16(size_t n, uint32_t seed, float scale = 1.0f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<bf16> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = __float2bfloat16_rn(dist(rng));
    return out;
}

std::vector<float> bf16_to_f32(const std::vector<bf16>& v) {
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = __bfloat162float(v[i]);
    return out;
}

std::vector<float> dequant_mxfp8_host(
    const std::vector<fp8_e4m3>& q, const std::vector<uint8_t>& sf,
    int32_t rows, int32_t cols) {
    const int32_t k_tiles = ((cols / 32) + 3) / 4;
    std::vector<float> out(static_cast<size_t>(rows) * cols);
    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t c = 0; c < cols; ++c) {
            const uint8_t e = sf[mxfp8_sf_offset(r, c / 32, k_tiles)];
            uint32_t bits = static_cast<uint32_t>(e) << 23;
            float s = 0.0f;
            std::memcpy(&s, &bits, 4);
            out[static_cast<size_t>(r) * cols + c] = static_cast<float>(q[static_cast<size_t>(r) * cols + c]) * s;
        }
    }
    return out;
}

double cos_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

double max_abs(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(static_cast<double>(a[i]) - b[i]));
    return m;
}

void check(bool cond, const char* name, double metric, const char* unit) {
    std::printf("  [%s] %-46s | %s = %.6f\n", cond ? "PASS" : "FAIL", name, unit, metric);
    if (!cond) throw std::runtime_error(std::string("Test failed: ") + name);
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        cudaDeviceProp prop{};
        BK_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        std::printf("GPU: %s (sm_%d%d, %d SMs)\n\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

        GemmEngine gemm;
        GpuArena arena(256ULL * 1024 * 1024);
        cudaStream_t stream = nullptr;
        BK_CUDA_CHECK(cudaStreamCreate(&stream));

        // 1. MXFP8 GEMM (non-128-aligned M=137 with zero-pad) & W8A16 Decode GEMV (M=1,4,8)
        std::printf("=== 1. MXFP8 GEMM & Vectorized W8A16 Decode GEMV ===\n");
        {
            GpuArena::Scope s(arena);
            const int32_t M = 137, pad_M = 256, N = 512, K = 1024;
            auto hA = rand_bf16(M * K, 1, 0.5f);
            auto hB = rand_bf16(N * K, 2, 0.2f);
            auto hBias = rand_bf16(N, 3, 0.1f);

            bf16* dA = arena.alloc<bf16>(M * K);
            bf16* dB = arena.alloc<bf16>(N * K);
            bf16* dBias = arena.alloc<bf16>(N);
            bf16* dC_bf16 = arena.alloc<bf16>(M * N);
            bf16* dC_mx   = arena.alloc<bf16>(pad_M * N);
            fp8_e4m3* dAq = arena.alloc<fp8_e4m3>(pad_M * K);
            uint8_t*  dAs = arena.alloc<uint8_t>(mxfp8_sf_bytes(pad_M, K));
            fp8_e4m3* dBq = arena.alloc<fp8_e4m3>(N * K);
            uint8_t*  dBs = arena.alloc<uint8_t>(mxfp8_sf_bytes(N, K));

            BK_CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice));
            BK_CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * 2, cudaMemcpyHostToDevice));
            BK_CUDA_CHECK(cudaMemcpy(dBias, hBias.data(), hBias.size() * 2, cudaMemcpyHostToDevice));

            gemm.gemm_bf16_nt(dA, dB, dC_bf16, M, N, K, stream, dBias);
            launch_quantize_bf16_to_mxfp8(dA, dAq, dAs, M, pad_M, K, stream);
            quantize_weight_bf16_to_mxfp8(dB, dBq, dBs, N, K, stream);
            gemm.gemm_mxfp8_nt(dAq, dAs, dBq, dBs, dC_mx, pad_M, N, K, stream, dBias);
            BK_CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<bf16> o_bf(M * N), o_mx(M * N);
            BK_CUDA_CHECK(cudaMemcpy(o_bf.data(), dC_bf16, M * N * 2, cudaMemcpyDeviceToHost));
            BK_CUDA_CHECK(cudaMemcpy(o_mx.data(), dC_mx,   M * N * 2, cudaMemcpyDeviceToHost));
            double c = cos_sim(bf16_to_f32(o_bf), bf16_to_f32(o_mx));
            check(c > 0.996, "cuBLASLt MXFP8 GEMM (M=137 padded->256)", c, "CosSim");

            // W8A16 GEMV M=1, 4, 8 (BF16 & FP32 out)
            MxFp8Weight W{dBq, dBs};
            for (int32_t m_dec : {1, 4, 8}) {
                bf16*  dOut_bf  = arena.alloc<bf16>(m_dec * N);
                float* dOut_f32 = arena.alloc<float>(m_dec * N);
                bf16*  dRef_bf  = arena.alloc<bf16>(m_dec * N);
                gemm.gemm_bf16_nt(dA, dB, dRef_bf, m_dec, N, K, stream, dBias);
                gemm.gemv_mxfp8_w8a16(dA, W, dOut_bf, m_dec, N, K, stream, dBias);
                gemm.gemv_mxfp8_w8a16_f32out(dA, W, dOut_f32, m_dec, N, K, stream);
                BK_CUDA_CHECK(cudaStreamSynchronize(stream));

                std::vector<bf16> h_ref(m_dec * N), h_w8(m_dec * N);
                std::vector<float> h_f32(m_dec * N);
                BK_CUDA_CHECK(cudaMemcpy(h_ref.data(), dRef_bf, m_dec * N * 2, cudaMemcpyDeviceToHost));
                BK_CUDA_CHECK(cudaMemcpy(h_w8.data(),  dOut_bf, m_dec * N * 2, cudaMemcpyDeviceToHost));
                BK_CUDA_CHECK(cudaMemcpy(h_f32.data(), dOut_f32, m_dec * N * 4, cudaMemcpyDeviceToHost));

                double c1 = cos_sim(bf16_to_f32(h_ref), bf16_to_f32(h_w8));
                char name[64];
                std::snprintf(name, sizeof(name), "W8A16 MXFP8 GEMV BF16-out (M=%d)", m_dec);
                check(c1 > 0.998, name, c1, "CosSim");

                // Also verify f32out without bias
                gemm.gemm_bf16_nt(dA, dB, dRef_bf, m_dec, N, K, stream, nullptr);
                BK_CUDA_CHECK(cudaStreamSynchronize(stream));
                BK_CUDA_CHECK(cudaMemcpy(h_ref.data(), dRef_bf, m_dec * N * 2, cudaMemcpyDeviceToHost));
                double c2 = cos_sim(bf16_to_f32(h_ref), h_f32);
                std::snprintf(name, sizeof(name), "W8A16 MXFP8 GEMV FP32-out (M=%d)", m_dec);
                check(c2 > 0.998, name, c2, "CosSim");
            }
        }

        // 2. Norms (BF16 & Zero-Quant MXFP8 across fast paths 1024/1536/2048 and general path 3072)
        std::printf("\n=== 2. Fused Norms (RMSNorm, Sandwich Norm, LayerNorm+GELU_erf) ===\n");
        for (int32_t dim : {1024, 1536, 2048, 3072}) {
            GpuArena::Scope s(arena);
            const int32_t rows = 17, pad_r = 128;
            auto hSub = rand_bf16(rows * dim, 10 + dim, 0.5f);
            auto hRes = rand_bf16(rows * dim, 20 + dim, 0.5f);
            auto hWp  = rand_bf16(dim, 30 + dim, 1.0f);
            auto hWn  = rand_bf16(dim, 40 + dim, 1.0f);

            bf16* dSub  = arena.alloc<bf16>(rows * dim);
            bf16* dRes1 = arena.alloc<bf16>(rows * dim);
            bf16* dRes2 = arena.alloc<bf16>(rows * dim);
            bf16* dWp   = arena.alloc<bf16>(dim);
            bf16* dWn   = arena.alloc<bf16>(dim);
            bf16* dNbf  = arena.alloc<bf16>(rows * dim);
            fp8_e4m3* dNq = arena.alloc<fp8_e4m3>(pad_r * dim);
            uint8_t*  dNs = arena.alloc<uint8_t>(mxfp8_sf_bytes(pad_r, dim));

            BK_CUDA_CHECK(cudaMemcpy(dSub,  hSub.data(), hSub.size() * 2, cudaMemcpyHostToDevice));
            BK_CUDA_CHECK(cudaMemcpy(dRes1, hRes.data(), hRes.size() * 2, cudaMemcpyHostToDevice));
            BK_CUDA_CHECK(cudaMemcpy(dRes2, hRes.data(), hRes.size() * 2, cudaMemcpyHostToDevice));
            BK_CUDA_CHECK(cudaMemcpy(dWp,   hWp.data(),  hWp.size() * 2,  cudaMemcpyHostToDevice));
            BK_CUDA_CHECK(cudaMemcpy(dWn,   hWn.data(),  hWn.size() * 2,  cudaMemcpyHostToDevice));

            launch_postnorm_res_prenorm(dSub, dWp, dRes1, dWn, dNbf, rows, dim, 1e-5f, stream);
            launch_postnorm_res_prenorm_mxfp8(dSub, dWp, dRes2, dWn, dNq, dNs, rows, pad_r, dim, 1e-5f, stream);
            BK_CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<bf16> o_bf(rows * dim);
            std::vector<fp8_e4m3> o_q(pad_r * dim);
            std::vector<uint8_t>  o_s(mxfp8_sf_bytes(pad_r, dim));
            BK_CUDA_CHECK(cudaMemcpy(o_bf.data(), dNbf, o_bf.size() * 2, cudaMemcpyDeviceToHost));
            BK_CUDA_CHECK(cudaMemcpy(o_q.data(),  dNq,  o_q.size(),      cudaMemcpyDeviceToHost));
            BK_CUDA_CHECK(cudaMemcpy(o_s.data(),  dNs,  o_s.size(),      cudaMemcpyDeviceToHost));

            auto dq = dequant_mxfp8_host(o_q, o_s, rows, dim);
            double c = cos_sim(bf16_to_f32(o_bf), dq);
            char name[64];
            std::snprintf(name, sizeof(name), "PostNorm+Res+PreNorm MXFP8 vs BF16 (dim=%d)", dim);
            check(c > 0.998, name, c, "CosSim");
        }
        {
            GpuArena::Scope s(arena);
            const int32_t rows = 8, dim = 1536;
            auto hX = rand_bf16(rows * dim, 50, 1.0f);
            auto hW = rand_bf16(dim, 51, 1.0f);
            auto hB = rand_bf16(dim, 52, 0.2f);
            bf16* dX = arena.alloc<bf16>(rows * dim);
            bf16* dW = arena.alloc<bf16>(dim);
            bf16* dB = arena.alloc<bf16>(dim);
            bf16* dO = arena.alloc<bf16>(rows * dim);
            BK_CUDA_CHECK(cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice));
            BK_CUDA_CHECK(cudaMemcpy(dW, hW.data(), hW.size() * 2, cudaMemcpyHostToDevice));
            BK_CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * 2, cudaMemcpyHostToDevice));
            launch_layernorm_gelu_erf(dX, dW, dB, dO, rows, dim, 1e-5f, stream);
            BK_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<bf16> hO(rows * dim);
            BK_CUDA_CHECK(cudaMemcpy(hO.data(), dO, hO.size() * 2, cudaMemcpyDeviceToHost));

            std::vector<float> ref(rows * dim);
            for (int r = 0; r < rows; ++r) {
                double mean = 0.0;
                for (int d = 0; d < dim; ++d) mean += __bfloat162float(hX[r * dim + d]);
                mean /= dim;
                double var = 0.0;
                for (int d = 0; d < dim; ++d) { double df = __bfloat162float(hX[r * dim + d]) - mean; var += df * df; }
                double rs = 1.0 / std::sqrt(var / dim + 1e-5);
                for (int d = 0; d < dim; ++d) {
                    double v = (__bfloat162float(hX[r * dim + d]) - mean) * rs * __bfloat162float(hW[d]) + __bfloat162float(hB[d]);
                    ref[r * dim + d] = static_cast<float>(0.5 * v * (1.0 + std::erf(v * 0.7071067811865475)));
                }
            }
            check(cos_sim(ref, bf16_to_f32(hO)) > 0.9999, "LayerNorm + exact GELU_erf vs CPU FP32",
                  cos_sim(ref, bf16_to_f32(hO)), "CosSim");
        }

        // 3. Fused SwiGLU & GeGLU (BF16 & MXFP8)
        std::printf("\n=== 3. Fused SwiGLU & GeGLU (BF16 & Zero-Quant MXFP8) ===\n");
        {
            GpuArena::Scope s(arena);
            const int32_t rows = 23, pad_r = 128, d_ff = 2048;
            auto hGU = rand_bf16(rows * 2 * d_ff, 60, 1.0f);
            bf16* dGU = arena.alloc<bf16>(rows * 2 * d_ff);
            bf16* dO  = arena.alloc<bf16>(rows * d_ff);
            fp8_e4m3* dOq = arena.alloc<fp8_e4m3>(pad_r * d_ff);
            uint8_t*  dOs = arena.alloc<uint8_t>(mxfp8_sf_bytes(pad_r, d_ff));
            BK_CUDA_CHECK(cudaMemcpy(dGU, hGU.data(), hGU.size() * 2, cudaMemcpyHostToDevice));

            launch_fused_swiglu(dGU, dO, rows, d_ff, stream);
            launch_fused_swiglu_mxfp8(dGU, dOq, dOs, rows, pad_r, d_ff, stream);
            BK_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<bf16> hO(rows * d_ff);
            std::vector<fp8_e4m3> hOq(pad_r * d_ff);
            std::vector<uint8_t>  hOs(mxfp8_sf_bytes(pad_r, d_ff));
            BK_CUDA_CHECK(cudaMemcpy(hO.data(),  dO,  hO.size() * 2, cudaMemcpyDeviceToHost));
            BK_CUDA_CHECK(cudaMemcpy(hOq.data(), dOq, hOq.size(),    cudaMemcpyDeviceToHost));
            BK_CUDA_CHECK(cudaMemcpy(hOs.data(), dOs, hOs.size(),    cudaMemcpyDeviceToHost));
            check(cos_sim(bf16_to_f32(hO), dequant_mxfp8_host(hOq, hOs, rows, d_ff)) > 0.998,
                  "Fused SwiGLU MXFP8 vs BF16", cos_sim(bf16_to_f32(hO), dequant_mxfp8_host(hOq, hOs, rows, d_ff)), "CosSim");

            launch_fused_geglu(dGU, dO, rows, d_ff, stream);
            launch_fused_geglu_mxfp8(dGU, dOq, dOs, rows, pad_r, d_ff, stream);
            BK_CUDA_CHECK(cudaStreamSynchronize(stream));
            BK_CUDA_CHECK(cudaMemcpy(hO.data(),  dO,  hO.size() * 2, cudaMemcpyDeviceToHost));
            BK_CUDA_CHECK(cudaMemcpy(hOq.data(), dOq, hOq.size(),    cudaMemcpyDeviceToHost));
            BK_CUDA_CHECK(cudaMemcpy(hOs.data(), dOs, hOs.size(),    cudaMemcpyDeviceToHost));
            check(cos_sim(bf16_to_f32(hO), dequant_mxfp8_host(hOq, hOs, rows, d_ff)) > 0.998,
                  "Fused GeGLU MXFP8 vs BF16", cos_sim(bf16_to_f32(hO), dequant_mxfp8_host(hOq, hOs, rows, d_ff)), "CosSim");
        }

        // 4. Bidirectional FlashAttention d=64 (m16n8k16 BF16 & m16n8k32 FP8 -> MXFP8)
        std::printf("\n=== 4. Tensor Core FlashAttention (Bidir d=64 & Causal GQA d=128) ===\n");
        {
            GpuArena::Scope s(arena);
            const int32_t N = 192, pad_N = 256, H = 8, d = 64;
            const float scale = 1.0f / std::sqrt(static_cast<float>(d));
            auto hQKV = rand_bf16(N * 3 * H * d, 70, 0.5f);
            auto hQn  = rand_bf16(d, 71, 1.0f);
            auto hKn  = rand_bf16(d, 72, 1.0f);
            std::vector<int32_t> hPy(N), hPx(N);
            for (int i = 0; i < N; ++i) { hPy[i] = i / 16; hPx[i] = i % 16; }

            bf16* dQKV = arena.alloc<bf16>(hQKV.size());
            bf16* dQn  = arena.alloc<bf16>(d);
            bf16* dKn  = arena.alloc<bf16>(d);
            int32_t* dPy = arena.alloc<int32_t>(N);
            int32_t* dPx = arena.alloc<int32_t>(N);
            bf16* dQb = arena.alloc<bf16>(N * H * d);
            bf16* dKb = arena.alloc<bf16>(N * H * d);
            bf16* dVb = arena.alloc<bf16>(N * H * d);
            bf16* dOb = arena.alloc<bf16>(N * H * d);
            fp8_e4m3* dQf = arena.alloc<fp8_e4m3>(N * H * d);
            fp8_e4m3* dKf = arena.alloc<fp8_e4m3>(N * H * d);
            fp8_e4m3* dVf = arena.alloc<fp8_e4m3>(N * H * d);
            float* dQs = arena.alloc<float>(N * H);
            float* dKs = arena.alloc<float>(N * H);
            float* dVs = arena.alloc<float>(N * H);
            fp8_e4m3* dOf = arena.alloc<fp8_e4m3>(pad_N * H * d);
            uint8_t*  dOs = arena.alloc<uint8_t>(mxfp8_sf_bytes(pad_N, H * d));

            BK_CUDA_CHECK(cudaMemcpy(dQKV, hQKV.data(), hQKV.size() * 2, cudaMemcpyHostToDevice));
            BK_CUDA_CHECK(cudaMemcpy(dQn,  hQn.data(),  d * 2,           cudaMemcpyHostToDevice));
            BK_CUDA_CHECK(cudaMemcpy(dKn,  hKn.data(),  d * 2,           cudaMemcpyHostToDevice));
            BK_CUDA_CHECK(cudaMemcpy(dPy,  hPy.data(),  N * 4,           cudaMemcpyHostToDevice));
            BK_CUDA_CHECK(cudaMemcpy(dPx,  hPx.data(),  N * 4,           cudaMemcpyHostToDevice));

            launch_vision_qkv_rope_bf16(dQKV, dQn, dKn, dPy, dPx, dQb, dKb, dVb, N, H, d, 10000.0f, 1e-5f, stream);
            launch_bidir_flash_attn_bf16(dQb, dKb, dVb, dOb, N, H, d, scale, stream);

            launch_vision_qkv_rope_fp8(dQKV, dQn, dKn, dPy, dPx, dQf, dKf, dVf, dQs, dKs, dVs, N, H, d, 10000.0f, 1e-5f, stream);
            launch_bidir_flash_attn_fp8_mxfp8_out(dQf, dKf, dVf, dQs, dKs, dVs, dOf, dOs, N, pad_N, H, d, scale, stream);
            BK_CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<bf16> hQ(N * H * d), hK(N * H * d), hV(N * H * d), hOb(N * H * d);
            std::vector<fp8_e4m3> hOf(pad_N * H * d);
            std::vector<uint8_t>  hOs(mxfp8_sf_bytes(pad_N, H * d));
            BK_CUDA_CHECK(cudaMemcpy(hQ.data(),  dQb, hQ.size() * 2,  cudaMemcpyDeviceToHost));
            BK_CUDA_CHECK(cudaMemcpy(hK.data(),  dKb, hK.size() * 2,  cudaMemcpyDeviceToHost));
            BK_CUDA_CHECK(cudaMemcpy(hV.data(),  dVb, hV.size() * 2,  cudaMemcpyDeviceToHost));
            BK_CUDA_CHECK(cudaMemcpy(hOb.data(), dOb, hOb.size() * 2, cudaMemcpyDeviceToHost));
            BK_CUDA_CHECK(cudaMemcpy(hOf.data(), dOf, hOf.size(),     cudaMemcpyDeviceToHost));
            BK_CUDA_CHECK(cudaMemcpy(hOs.data(), dOs, hOs.size(),     cudaMemcpyDeviceToHost));

            // CPU FP32 reference attention
            std::vector<float> ref(N * H * d, 0.0f);
            for (int h = 0; h < H; ++h) {
                for (int i = 0; i < N; ++i) {
                    std::vector<double> sc(N);
                    double mx = -1e30;
                    for (int j = 0; j < N; ++j) {
                        double dot = 0.0;
                        for (int k = 0; k < d; ++k)
                            dot += __bfloat162float(hQ[(i * H + h) * d + k]) * __bfloat162float(hK[(j * H + h) * d + k]);
                        sc[j] = dot * scale;
                        mx = std::max(mx, sc[j]);
                    }
                    double sum = 0.0;
                    for (int j = 0; j < N; ++j) { sc[j] = std::exp(sc[j] - mx); sum += sc[j]; }
                    for (int k = 0; k < d; ++k) {
                        double acc = 0.0;
                        for (int j = 0; j < N; ++j) acc += sc[j] * __bfloat162float(hV[(j * H + h) * d + k]);
                        ref[(i * H + h) * d + k] = static_cast<float>(acc / sum);
                    }
                }
            }
            check(cos_sim(ref, bf16_to_f32(hOb)) > 0.9999, "Bidir FlashAttn m16n8k16.bf16 vs CPU FP32",
                  cos_sim(ref, bf16_to_f32(hOb)), "CosSim");
            auto dq_of = dequant_mxfp8_host(hOf, hOs, N, H * d);
            check(cos_sim(ref, dq_of) > 0.994, "Bidir FlashAttn m16n8k32.e4m3->MXFP8 vs FP32",
                  cos_sim(ref, dq_of), "CosSim");
        }

        // 5. Causal GQA Prefill (m16n8k32.e4m3 d=128) & Split-KV FlashDecoding (M=1,4)
        {
            GpuArena::Scope s(arena);
            const int32_t Hq = 16, Hkv = 8, d = 128, M_pre = 160, pad_M = 256;
            const float scale = 1.0f / std::sqrt(static_cast<float>(d));
            auto hQKV = rand_bf16(M_pre * (Hq + 2 * Hkv) * d, 80, 0.4f);
            std::vector<int32_t> hPos(M_pre);
            for (int i = 0; i < M_pre; ++i) hPos[i] = i;

            bf16* dQKV = arena.alloc<bf16>(hQKV.size());
            int32_t* dPos = arena.alloc<int32_t>(M_pre);
            bf16* dQ  = arena.alloc<bf16>(M_pre * Hq * d);
            bf16* dKc = arena.alloc<bf16>(512 * Hkv * d);
            bf16* dVc = arena.alloc<bf16>(512 * Hkv * d);
            bf16* dOb = arena.alloc<bf16>(M_pre * Hq * d);

            BK_CUDA_CHECK(cudaMemcpy(dQKV, hQKV.data(), hQKV.size() * 2, cudaMemcpyHostToDevice));
            BK_CUDA_CHECK(cudaMemcpy(dPos, hPos.data(), M_pre * 4, cudaMemcpyHostToDevice));

            launch_decoder_qkv_mrope_kvwrite(dQKV, dPos, dPos, dPos, dQ, dKc, dVc, M_pre, 0, Hq, Hkv, d, 16, 24, 10000.0f, stream);
            launch_causal_gqa_bf16(dQ, dKc, dVc, dOb, nullptr, M_pre, 0, Hq, Hkv, d, scale, stream);

            fp8_e4m3* qf = arena.alloc<fp8_e4m3>(M_pre * Hq * d);
            fp8_e4m3* kf = arena.alloc<fp8_e4m3>(M_pre * Hkv * d);
            fp8_e4m3* vf = arena.alloc<fp8_e4m3>(M_pre * Hkv * d);
            float* qs = arena.alloc<float>(M_pre * Hq);
            float* ks = arena.alloc<float>(M_pre * Hkv);
            float* vs = arena.alloc<float>(M_pre * Hkv);
            fp8_e4m3* dOf = arena.alloc<fp8_e4m3>(pad_M * Hq * d);
            uint8_t*  dOs = arena.alloc<uint8_t>(mxfp8_sf_bytes(pad_M, Hq * d));
            launch_causal_gqa_prefill_fp8_mxfp8_out(dQ, dKc, dVc, qf, kf, vf, qs, ks, vs, dOf, dOs, M_pre, pad_M, 0, Hq, Hkv, d, scale, stream);
            BK_CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<bf16> hOb(M_pre * Hq * d);
            std::vector<fp8_e4m3> hOf(pad_M * Hq * d);
            std::vector<uint8_t>  hOs(mxfp8_sf_bytes(pad_M, Hq * d));
            BK_CUDA_CHECK(cudaMemcpy(hOb.data(), dOb, hOb.size() * 2, cudaMemcpyDeviceToHost));
            BK_CUDA_CHECK(cudaMemcpy(hOf.data(), dOf, hOf.size(),     cudaMemcpyDeviceToHost));
            BK_CUDA_CHECK(cudaMemcpy(hOs.data(), dOs, hOs.size(),     cudaMemcpyDeviceToHost));
            double cp = cos_sim(bf16_to_f32(hOb), dequant_mxfp8_host(hOf, hOs, M_pre, Hq * d));
            check(cp > 0.995, "Causal GQA Prefill m16n8k32.e4m3->MXFP8 d=128", cp, "CosSim");

            // Split-KV FlashDecoding M=4 at kv_offset = M_pre - 4 vs exact non-split
            float* split_scr = arena.alloc<float>(4 * Hq * 32 * 130);
            bf16*  dSplitOut = arena.alloc<bf16>(4 * Hq * d);
            bf16*  dNoSplit  = arena.alloc<bf16>(4 * Hq * d);
            launch_causal_gqa_bf16(dQ + (M_pre - 4) * Hq * d, dKc, dVc, dSplitOut, split_scr, 4, M_pre - 4, Hq, Hkv, d, scale, stream);
            launch_causal_gqa_bf16(dQ + (M_pre - 4) * Hq * d, dKc, dVc, dNoSplit,  nullptr,   4, M_pre - 4, Hq, Hkv, d, scale, stream);
            BK_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<bf16> hSp(4 * Hq * d), hNs(4 * Hq * d);
            BK_CUDA_CHECK(cudaMemcpy(hSp.data(), dSplitOut, hSp.size() * 2, cudaMemcpyDeviceToHost));
            BK_CUDA_CHECK(cudaMemcpy(hNs.data(), dNoSplit,  hNs.size() * 2, cudaMemcpyDeviceToHost));
            double ma = max_abs(bf16_to_f32(hSp), bf16_to_f32(hNs));
            check(ma < 0.02, "Register-Only Split-KV FlashDecoding (M=4, GQA 16Q/8KV)", ma, "MaxAbs");

            // Dynamic dev_kv_offset inside a Zero-Recapture CUDA Graph!
            int32_t* dKvOff = arena.alloc<int32_t>(1);
            int32_t  hKvOff = M_pre - 4;
            BK_CUDA_CHECK(cudaMemcpy(dKvOff, &hKvOff, sizeof(int32_t), cudaMemcpyHostToDevice));
            bf16* dGraphOut = arena.alloc<bf16>(4 * Hq * d);
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            BK_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            launch_causal_gqa_bf16(dQ + (M_pre - 4) * Hq * d, dKc, dVc, dGraphOut, split_scr, 4, 0, Hq, Hkv, d, scale, stream, dKvOff);
            BK_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            BK_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
            BK_CUDA_CHECK(cudaGraphDestroy(graph));
            BK_CUDA_CHECK(cudaGraphLaunch(exec, stream));
            BK_CUDA_CHECK(cudaStreamSynchronize(stream));
            BK_CUDA_CHECK(cudaGraphExecDestroy(exec));
            std::vector<bf16> hGr(4 * Hq * d);
            BK_CUDA_CHECK(cudaMemcpy(hGr.data(), dGraphOut, hGr.size() * 2, cudaMemcpyDeviceToHost));
            double ma_g = max_abs(bf16_to_f32(hGr), bf16_to_f32(hNs));
            check(ma_g < 0.02, "CUDA-Graph Dynamic dev_kv_offset FlashDecoding (M=4)", ma_g, "MaxAbs");
        }

        // 6. Sampling: GPU Argmax (vocab=59392)
        std::printf("\n=== 5. Embedding Lookup & GPU Argmax ===\n");
        {
            GpuArena::Scope s(arena);
            const int32_t rows = 4, V = 59392;
            std::vector<float> hLogits(rows * V, -1.0f);
            const int32_t expected[4] = {0, 12345, 59391, 42424};
            for (int r = 0; r < rows; ++r) hLogits[r * V + expected[r]] = 9.5f;
            float* dL = arena.alloc<float>(rows * V);
            int32_t* dI = arena.alloc<int32_t>(rows);
            BK_CUDA_CHECK(cudaMemcpy(dL, hLogits.data(), hLogits.size() * 4, cudaMemcpyHostToDevice));
            launch_argmax_f32(dL, dI, rows, V, stream);
            BK_CUDA_CHECK(cudaStreamSynchronize(stream));
            int32_t got[4] = {};
            BK_CUDA_CHECK(cudaMemcpy(got, dI, rows * 4, cudaMemcpyDeviceToHost));
            bool ok = true;
            for (int r = 0; r < rows; ++r) ok &= (got[r] == expected[r]);
            check(ok, "GPU Argmax (4 x 59392 vocab)", ok ? 1.0 : 0.0, "Exact");
        }

        // 7. Blackwell Native NVFP4 (CUDA_R_4F_E2M1 + VEC16_UE4M3) GEMM & 128-bit uint4 W4A16 GEMV
        std::printf("\n=== 6. Blackwell Native NVFP4 (VEC16_UE4M3) GEMM & W4A16 GEMV ===\n");
        {
            GpuArena::Scope s(arena);
            const int32_t M = 128, N = 512, K = 1024;
            auto hA_b = rand_bf16(M * K, 701, 0.5f);
            auto hW_b = rand_bf16(N * K, 702, 0.2f);
            auto hB_b = rand_bf16(N,     703, 0.1f);

            bf16* dA = arena.alloc<bf16>(M * K);
            bf16* dW = arena.alloc<bf16>(N * K);
            bf16* dB = arena.alloc<bf16>(N);
            bf16* dC_ref = arena.alloc<bf16>(M * N);
            bf16* dC_fp4 = arena.alloc<bf16>(M * N);
            float* dCf_fp4 = arena.alloc<float>(4 * N);
            float* dSc = arena.alloc<float>(4);
            BK_CUDA_CHECK(cudaMemcpy(dA, hA_b.data(), hA_b.size() * 2, cudaMemcpyHostToDevice));
            BK_CUDA_CHECK(cudaMemcpy(dW, hW_b.data(), hW_b.size() * 2, cudaMemcpyHostToDevice));
            BK_CUDA_CHECK(cudaMemcpy(dB, hB_b.data(), hB_b.size() * 2, cudaMemcpyHostToDevice));

            uint8_t* dA4  = arena.alloc<uint8_t>(nvfp4_data_bytes(M, K));
            uint8_t* dAsf = arena.alloc<uint8_t>(nvfp4_sf_bytes(M, K));
            uint8_t* dW4  = arena.alloc<uint8_t>(nvfp4_data_bytes(N, K));
            uint8_t* dWsf = arena.alloc<uint8_t>(nvfp4_sf_bytes(N, K));

            const float w_gscale = quantize_weight_bf16_to_nvfp4(dW, dW4, dWsf, N, K, dSc, stream);
            launch_compute_nvfp4_global_scale_bf16(dA, static_cast<int64_t>(M) * K, dSc, stream);
            launch_quantize_bf16_to_nvfp4(dA, dA4, dAsf, dSc, 1.0f, M, M, K, stream);
            float a_gscale = 1.0f;
            BK_CUDA_CHECK(cudaMemcpyAsync(&a_gscale, dSc, sizeof(float), cudaMemcpyDeviceToHost, stream));
            BK_CUDA_CHECK(cudaStreamSynchronize(stream));

            gemm.gemm_bf16_nt(dA, dW, dC_ref, M, N, K, stream, dB);
            gemm.gemm_nvfp4_nt(dA4, dAsf, dW4, dWsf, dC_fp4, M, N, K, a_gscale * w_gscale, stream, nullptr, dB);
            BK_CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<bf16> hRef(M * N), hOut(M * N);
            BK_CUDA_CHECK(cudaMemcpy(hRef.data(), dC_ref, hRef.size() * 2, cudaMemcpyDeviceToHost));
            BK_CUDA_CHECK(cudaMemcpy(hOut.data(), dC_fp4, hOut.size() * 2, cudaMemcpyDeviceToHost));
            check(cos_sim(bf16_to_f32(hRef), bf16_to_f32(hOut)) > 0.985,
                  "NVFP4 cuBLASLt GEMM (VEC16_UE4M3 + Bias)", cos_sim(bf16_to_f32(hRef), bf16_to_f32(hOut)), "CosSim");

            NvFp4Weight w4{dW4, dWsf, w_gscale};
            gemm.gemv_nvfp4_w4a16(dA, w4, dC_fp4, 1, N, K, stream, dB);
            gemm.gemv_nvfp4_w4a16_f32out(dA, w4, dCf_fp4, 4, N, K, stream);
            BK_CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<bf16> hG1(N);
            BK_CUDA_CHECK(cudaMemcpy(hG1.data(), dC_fp4, N * 2, cudaMemcpyDeviceToHost));
            std::vector<float> ref1(N);
            for (int i = 0; i < N; ++i) ref1[i] = __bfloat162float(hRef[i]);
            check(cos_sim(ref1, bf16_to_f32(hG1)) > 0.990,
                  "NVFP4 W4A16 uint4 vec32 GEMV (M=1, BF16+Bias)", cos_sim(ref1, bf16_to_f32(hG1)), "CosSim");

            gemm.gemm_bf16_nt_f32out(dA, dW, dCf_fp4 + 0, 4, N, K, stream); // compare vs fresh f32out
            std::vector<float> ref4(4 * N), got4(4 * N);
            BK_CUDA_CHECK(cudaMemcpy(ref4.data(), dCf_fp4, 4 * N * 4, cudaMemcpyDeviceToHost));
            gemm.gemv_nvfp4_w4a16_f32out(dA, w4, dCf_fp4, 4, N, K, stream);
            BK_CUDA_CHECK(cudaStreamSynchronize(stream));
            BK_CUDA_CHECK(cudaMemcpy(got4.data(), dCf_fp4, 4 * N * 4, cudaMemcpyDeviceToHost));
            check(cos_sim(ref4, got4) > 0.990,
                  "NVFP4 W4A16 uint4 vec32 GEMV (M=4, FP32 out)", cos_sim(ref4, got4), "CosSim");
        }

        cudaStreamDestroy(stream);
        std::printf("\nALL NUMERICAL UNIT TESTS PASSED!\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "TEST FAILED: %s\n", e.what());
        return 1;
    }
}
