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
#include <functional>
#include <vector>

using namespace blackwell;

namespace {

double bench_ms(cudaStream_t stream, int warmup, int iters, const std::function<void()>& fn) {
    cudaEvent_t e0{}, e1{};
    BK_CUDA_CHECK(cudaEventCreate(&e0));
    BK_CUDA_CHECK(cudaEventCreate(&e1));
    for (int i = 0; i < warmup; ++i) fn();
    BK_CUDA_CHECK(cudaEventRecord(e0, stream));
    for (int i = 0; i < iters; ++i) fn();
    BK_CUDA_CHECK(cudaEventRecord(e1, stream));
    BK_CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    BK_CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return static_cast<double>(ms) / iters;
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    cudaDeviceProp prop{};
    BK_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU: %s (sm_%d%d, %d SMs, %.2f GB VRAM)\n\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));

    GemmEngine gemm;
    GpuArena arena(512ULL * 1024 * 1024);
    cudaStream_t stream = nullptr;
    BK_CUDA_CHECK(cudaStreamCreate(&stream));

    // 1. Compute-bound GEMM: BF16 vs Blackwell Native MXFP8 vs NVFP4 (VEC16_UE4M3)
    std::printf("=== 1. cuBLASLt GEMM: BF16 vs MXFP8 (VEC32_UE8M0) vs NVFP4 (VEC16_UE4M3) ===\n");
    struct GemmShape { int32_t M, N, K; const char* tag; };
    const GemmShape gshapes[] = {
        {1024,  4096, 1024, "ViT MLP Gate/Up  (1024x4096x1024)"},
        {4096,  8192, 1024, "ViT Fused GateUp (4096x8192x1024)"},
        {1024, 12288, 4096, "8B Prefill MLP  (1024x12288x4096)"},
        {2048,  4096, 4096, "Large 4K Square  (2048x4096x4096)"},
    };
    for (auto [M, N, K, tag] : gshapes) {
        GpuArena::Scope s(arena);
        bf16* dA = arena.alloc<bf16>(static_cast<size_t>(M) * K);
        bf16* dB = arena.alloc<bf16>(static_cast<size_t>(N) * K);
        bf16* dC = arena.alloc<bf16>(static_cast<size_t>(M) * N);
        fp8_e4m3* dAq = arena.alloc<fp8_e4m3>(static_cast<size_t>(M) * K);
        uint8_t*  dAs = arena.alloc<uint8_t>(mxfp8_sf_bytes(M, K));
        fp8_e4m3* dBq = arena.alloc<fp8_e4m3>(static_cast<size_t>(N) * K);
        uint8_t*  dBs = arena.alloc<uint8_t>(mxfp8_sf_bytes(N, K));
        uint8_t*  dA4 = arena.alloc<uint8_t>(nvfp4_data_bytes(M, K));
        uint8_t*  dA4s = arena.alloc<uint8_t>(nvfp4_sf_bytes(M, K));
        uint8_t*  dB4 = arena.alloc<uint8_t>(nvfp4_data_bytes(N, K));
        uint8_t*  dB4s = arena.alloc<uint8_t>(nvfp4_sf_bytes(N, K));
        float*    dSc = arena.alloc<float>(4);
        BK_CUDA_CHECK(cudaMemsetAsync(dA, 0x3C, static_cast<size_t>(M) * K * 2, stream));
        BK_CUDA_CHECK(cudaMemsetAsync(dB, 0x3C, static_cast<size_t>(N) * K * 2, stream));
        launch_quantize_bf16_to_mxfp8(dA, dAq, dAs, M, M, K, stream);
        quantize_weight_bf16_to_mxfp8(dB, dBq, dBs, N, K, stream);
        float w4_gs = quantize_weight_bf16_to_nvfp4(dB, dB4, dB4s, N, K, dSc, stream);
        launch_quantize_bf16_to_nvfp4(dA, dA4, dA4s, nullptr, 1.0f / 64.0f, M, M, K, stream);

        const double flops = 2.0 * M * N * K;
        const double ms_bf = bench_ms(stream, 5, 30, [&]() { gemm.gemm_bf16_nt(dA, dB, dC, M, N, K, stream); });
        const double ms_mx = bench_ms(stream, 5, 30, [&]() { gemm.gemm_mxfp8_nt(dAq, dAs, dBq, dBs, dC, M, N, K, stream); });
        const double ms_f4 = bench_ms(stream, 5, 30, [&]() { gemm.gemm_nvfp4_nt(dA4, dA4s, dB4, dB4s, dC, M, N, K, w4_gs / 64.0f, stream); });
        std::printf("  %-35s | BF16: %5.1f | MXFP8: %5.1f | NVFP4: %5.1f TF/s (%.2fx BF16)\n",
                    tag, flops / (ms_bf * 1e9), flops / (ms_mx * 1e9), flops / (ms_f4 * 1e9), ms_bf / ms_f4);
    }

    // 2. Memory-bound Decode GEMV (L2-cold GDDR7 rotation): BF16 vs Vectorized W8A16 MXFP8 (M=1, M=4)
    std::printf("\n=== 2. Decode GEMV (L2-Cold GDDR7): BF16 vs Blackwell W8A16 MXFP8 ===\n");
    struct GemvShape { int32_t M, N, K; const char* tag; };
    const GemvShape vshapes[] = {
        {1,  9216, 1536, "LLM MLP M=1      (9216x1536)"},
        {4,  9216, 1536, "MTP-3 Verify M=4 (9216x1536)"},
        {1, 59392, 1536, "LM Head M=1     (59392x1536)"},
        {4, 59392, 1536, "LM Head M=4     (59392x1536)"},
    };
    for (auto [M, N, K, tag] : vshapes) {
        GpuArena::Scope s(arena);
        const int32_t n_slots = (static_cast<size_t>(N) * K * 2 < 48ULL * 1024 * 1024) ? 6 : 1;
        bf16*  dA  = arena.alloc<bf16>(static_cast<size_t>(M) * K);
        bf16*  dC  = arena.alloc<bf16>(static_cast<size_t>(M) * N);
        float* dCf = arena.alloc<float>(static_cast<size_t>(M) * N);
        std::vector<bf16*> dB_list(n_slots);
        std::vector<MxFp8Weight> W_list(n_slots);
        for (int32_t sl = 0; sl < n_slots; ++sl) {
            dB_list[sl] = arena.alloc<bf16>(static_cast<size_t>(N) * K);
            fp8_e4m3* dBq = arena.alloc<fp8_e4m3>(static_cast<size_t>(N) * K);
            uint8_t*  dBs = arena.alloc<uint8_t>(mxfp8_sf_bytes(N, K));
            quantize_weight_bf16_to_mxfp8(dB_list[sl], dBq, dBs, N, K, stream);
            W_list[sl] = MxFp8Weight{dBq, dBs};
        }

        const double bytes_bf = static_cast<double>(N) * K * 2.0;
        const double bytes_mx = static_cast<double>(N) * K * 1.03125;
        int idx_bf = 0, idx_mx = 0;
        const double ms_bf = bench_ms(stream, 8, 64, [&]() {
            const bf16* B = dB_list[(idx_bf++) % n_slots];
            if (N > 20000) gemm.gemm_bf16_nt_f32out(dA, B, dCf, M, N, K, stream);
            else           gemm.gemm_bf16_nt(dA, B, dC, M, N, K, stream);
        });
        const double ms_mx = bench_ms(stream, 8, 64, [&]() {
            const MxFp8Weight& W = W_list[(idx_mx++) % n_slots];
            if (N > 20000) gemm.gemv_mxfp8_w8a16_f32out(dA, W, dCf, M, N, K, stream);
            else           gemm.gemv_mxfp8_w8a16(dA, W, dC, M, N, K, stream);
        });
        std::printf("  %-30s | BF16: %6.3f ms (%5.1f GB/s) | W8A16: %6.3f ms (%5.1f GB/s) | %.2fx\n",
                    tag, ms_bf, bytes_bf / (ms_bf * 1e6), ms_mx, bytes_mx / (ms_mx * 1e6), ms_bf / ms_mx);
    }

    // 2b. Memory-bound Decode GEMV (L2-cold GDDR7 rotation): W4A16 NVFP4 vs W8A16 MXFP8
    std::printf("\n=== 2b. Decode GEMV (L2-Cold GDDR7): Blackwell W4A16 NVFP4 (uint4 vec32) ===\n");
    const GemvShape v4shapes[] = {
        {1, 12288, 4096, "8B MLP M=1      (12288x4096)"},
        {4, 12288, 4096, "8B Verify M=4   (12288x4096)"},
        {1,  4096, 4096, "8B Proj M=1      (4096x4096)"},
    };
    for (auto [M, N, K, tag] : v4shapes) {
        GpuArena::Scope s(arena);
        const int32_t n_slots = 4; // rotate > 110 MB weights to stay 100% L2-cold on 32 MB L2!
        bf16*  dA  = arena.alloc<bf16>(static_cast<size_t>(M) * K);
        bf16*  dC  = arena.alloc<bf16>(static_cast<size_t>(M) * N);
        float* dSc = arena.alloc<float>(4);
        bf16*  dTmp = arena.alloc<bf16>(static_cast<size_t>(N) * K);
        BK_CUDA_CHECK(cudaMemsetAsync(dTmp, 0x3C, static_cast<size_t>(N) * K * 2, stream));
        std::vector<MxFp8Weight> W8_list(n_slots);
        std::vector<NvFp4Weight> W4_list(n_slots);
        for (int32_t sl = 0; sl < n_slots; ++sl) {
            fp8_e4m3* q8 = arena.alloc<fp8_e4m3>(static_cast<size_t>(N) * K);
            uint8_t*  s8 = arena.alloc<uint8_t>(mxfp8_sf_bytes(N, K));
            quantize_weight_bf16_to_mxfp8(dTmp, q8, s8, N, K, stream);
            W8_list[sl] = MxFp8Weight{q8, s8};

            uint8_t* q4 = arena.alloc<uint8_t>(nvfp4_data_bytes(N, K));
            uint8_t* s4 = arena.alloc<uint8_t>(nvfp4_sf_bytes(N, K));
            float gs = quantize_weight_bf16_to_nvfp4(dTmp, q4, s4, N, K, dSc, stream);
            W4_list[sl] = NvFp4Weight{q4, s4, gs};
        }
        const double bytes_mx = static_cast<double>(N) * K * 1.03125;
        const double bytes_f4 = static_cast<double>(N) * K * 0.5625;
        int i8 = 0, i4 = 0;
        const double ms_mx = bench_ms(stream, 8, 64, [&]() { gemm.gemv_mxfp8_w8a16(dA, W8_list[(i8++) % n_slots], dC, M, N, K, stream); });
        const double ms_f4 = bench_ms(stream, 8, 64, [&]() { gemm.gemv_nvfp4_w4a16(dA, W4_list[(i4++) % n_slots], dC, M, N, K, stream); });
        std::printf("  %-30s | W8A16: %6.3f ms (%5.1f GB/s) | W4A16: %6.3f ms (%5.1f GB/s) | %.2fx\n",
                    tag, ms_mx, bytes_mx / (ms_mx * 1e6), ms_f4, bytes_f4 / (ms_f4 * 1e6), ms_mx / ms_f4);
    }

    // 3. Tensor Core FlashAttention: m16n8k16.bf16 vs m16n8k32.e4m3 -> Direct MXFP8
    std::printf("\n=== 3. Tensor Core FlashAttention (Bidir d=64 & Causal GQA d=128) ===\n");
    for (int32_t N : {1024, 4096}) {
        GpuArena::Scope s(arena);
        const int32_t H = 16, d = 64;
        const float scale = 0.125f;
        bf16* q = arena.alloc<bf16>(static_cast<size_t>(N) * H * d);
        bf16* k = arena.alloc<bf16>(static_cast<size_t>(N) * H * d);
        bf16* v = arena.alloc<bf16>(static_cast<size_t>(N) * H * d);
        bf16* o = arena.alloc<bf16>(static_cast<size_t>(N) * H * d);
        fp8_e4m3* qf = arena.alloc<fp8_e4m3>(static_cast<size_t>(N) * H * d);
        fp8_e4m3* kf = arena.alloc<fp8_e4m3>(static_cast<size_t>(N) * H * d);
        fp8_e4m3* vf = arena.alloc<fp8_e4m3>(static_cast<size_t>(N) * H * d);
        float* qs = arena.alloc<float>(static_cast<size_t>(N) * H);
        float* ks = arena.alloc<float>(static_cast<size_t>(N) * H);
        float* vs = arena.alloc<float>(static_cast<size_t>(N) * H);
        fp8_e4m3* of = arena.alloc<fp8_e4m3>(static_cast<size_t>(N) * H * d);
        uint8_t*  os = arena.alloc<uint8_t>(mxfp8_sf_bytes(N, H * d));

        const double flops = 4.0 * H * N * N * d;
        const double ms_bf = bench_ms(stream, 5, 25, [&]() { launch_bidir_flash_attn_bf16(q, k, v, o, N, H, d, scale, stream); });
        const double ms_fp = bench_ms(stream, 5, 25, [&]() { launch_bidir_flash_attn_fp8_mxfp8_out(qf, kf, vf, qs, ks, vs, of, os, N, N, H, d, scale, stream); });
        std::printf("  Bidir d=64 H=16 N=%-4d | m16n8k16 BF16: %6.3f ms (%5.1f TF/s) | m16n8k32 FP8->MXFP8: %6.3f ms (%5.1f TF/s) | %.2fx\n",
                    N, ms_bf, flops / (ms_bf * 1e9), ms_fp, flops / (ms_fp * 1e9), ms_bf / ms_fp);
    }

    // 4. Split-KV FlashDecoding (d=128 GQA 16Q/8KV)
    for (int32_t kv_len : {1024, 4096}) {
        GpuArena::Scope s(arena);
        const int32_t Hq = 16, Hkv = 8, d = 128;
        bf16* q  = arena.alloc<bf16>(4 * Hq * d);
        bf16* kc = arena.alloc<bf16>(static_cast<size_t>(kv_len + 4) * Hkv * d);
        bf16* vc = arena.alloc<bf16>(static_cast<size_t>(kv_len + 4) * Hkv * d);
        bf16* o  = arena.alloc<bf16>(4 * Hq * d);
        float* scr = arena.alloc<float>(4 * Hq * 32 * 130);
        const double kv_bytes = 2.0 * kv_len * Hkv * d * 2.0;
        const double ms_m1 = bench_ms(stream, 10, 100, [&]() { launch_causal_gqa_bf16(q, kc, vc, o, scr, 1, kv_len, Hq, Hkv, d, 0.088388f, stream); });
        const double ms_m4 = bench_ms(stream, 10, 100, [&]() { launch_causal_gqa_bf16(q, kc, vc, o, scr, 4, kv_len, Hq, Hkv, d, 0.088388f, stream); });
        std::printf("  Reg-Only Split-KV GQA d=128 KV=%-4d | M=1: %6.3f ms (%5.1f GB/s) | M=4 (MTP-3): %6.3f ms (%6.1f eff GB/s)\n",
                    kv_len, ms_m1, kv_bytes / (ms_m1 * 1e6), ms_m4, (4.0 * kv_bytes) / (ms_m4 * 1e6));
    }

    // 5. Zero-Quant Fused Norm & SwiGLU/GeGLU
    std::printf("\n=== 4. Zero-Quantization Fused Elementwise / Norm Kernels (N=4096) ===\n");
    {
        GpuArena::Scope s(arena);
        const int32_t rows = 4096, dim = 1536, d_ff = 4608;
        bf16* sub = arena.alloc<bf16>(static_cast<size_t>(rows) * dim);
        bf16* res = arena.alloc<bf16>(static_cast<size_t>(rows) * dim);
        bf16* w1  = arena.alloc<bf16>(dim);
        bf16* w2  = arena.alloc<bf16>(dim);
        fp8_e4m3* nq = arena.alloc<fp8_e4m3>(static_cast<size_t>(rows) * dim);
        uint8_t*  ns = arena.alloc<uint8_t>(mxfp8_sf_bytes(rows, dim));
        const double norm_bytes = static_cast<double>(rows) * dim * (2.0 + 2.0 + 2.0 + 1.03125); // read sub+res, write res+mxfp8
        const double ms_norm = bench_ms(stream, 10, 100, [&]() {
            launch_postnorm_res_prenorm_mxfp8(sub, w1, res, w2, nq, ns, rows, rows, dim, 1e-5f, stream);
        });
        std::printf("  PostNorm+Res+PreNorm->MXFP8 (4096x1536) | %6.3f ms (%5.1f GB/s)\n", ms_norm, norm_bytes / (ms_norm * 1e6));

        bf16* gu = arena.alloc<bf16>(static_cast<size_t>(rows) * 2 * d_ff);
        fp8_e4m3* sq = arena.alloc<fp8_e4m3>(static_cast<size_t>(rows) * d_ff);
        uint8_t*  ss = arena.alloc<uint8_t>(mxfp8_sf_bytes(rows, d_ff));
        const double glu_bytes = static_cast<double>(rows) * d_ff * (4.0 + 1.03125);
        const double ms_sw = bench_ms(stream, 10, 100, [&]() { launch_fused_swiglu_mxfp8(gu, sq, ss, rows, rows, d_ff, stream); });
        const double ms_ge = bench_ms(stream, 10, 100, [&]() { launch_fused_geglu_mxfp8(gu, sq, ss, rows, rows, d_ff, stream); });
        std::printf("  Fused SwiGLU->MXFP8         (4096x4608) | %6.3f ms (%5.1f GB/s)\n", ms_sw, glu_bytes / (ms_sw * 1e6));
        std::printf("  Fused GeGLU->MXFP8          (4096x4608) | %6.3f ms (%5.1f GB/s)\n", ms_ge, glu_bytes / (ms_ge * 1e6));

        // Zero-SMEM Vision QKV+Norm+2D RoPE->FP8 (N=4096, H=16, d=64)
        bf16* qkv_v = arena.alloc<bf16>(static_cast<size_t>(rows) * 3 * 16 * 64);
        bf16* qn_v  = arena.alloc<bf16>(64);
        bf16* kn_v  = arena.alloc<bf16>(64);
        int32_t* py = arena.alloc<int32_t>(rows);
        int32_t* px = arena.alloc<int32_t>(rows);
        fp8_e4m3* qf_v = arena.alloc<fp8_e4m3>(static_cast<size_t>(rows) * 16 * 64);
        fp8_e4m3* kf_v = arena.alloc<fp8_e4m3>(static_cast<size_t>(rows) * 16 * 64);
        fp8_e4m3* vf_v = arena.alloc<fp8_e4m3>(static_cast<size_t>(rows) * 16 * 64);
        float* qs_v = arena.alloc<float>(static_cast<size_t>(rows) * 16);
        float* ks_v = arena.alloc<float>(static_cast<size_t>(rows) * 16);
        float* vs_v = arena.alloc<float>(static_cast<size_t>(rows) * 16);
        const double rope_bytes = static_cast<double>(rows) * 3 * 16 * 64 * (2.0 + 1.0);
        const double ms_rope = bench_ms(stream, 10, 100, [&]() {
            launch_vision_qkv_rope_fp8(qkv_v, qn_v, kn_v, py, px, qf_v, kf_v, vf_v, qs_v, ks_v, vs_v, rows, 16, 64, 10000.0f, 1e-5f, stream);
        });
        std::printf("  Zero-SMEM Vision RoPE->FP8  (4096x3072) | %6.3f ms (%5.1f GB/s)\n", ms_rope, rope_bytes / (ms_rope * 1e6));

        // 2-Stage Multi-SM Float4 Argmax (vocab=59392)
        const int32_t V = 59392;
        float* logits = arena.alloc<float>(static_cast<size_t>(4) * V);
        int32_t* ids  = arena.alloc<int32_t>(4);
        const double ms_am1 = bench_ms(stream, 20, 200, [&]() { launch_argmax_f32(logits, ids, 1, V, stream); });
        const double ms_am4 = bench_ms(stream, 20, 200, [&]() { launch_argmax_f32(logits, ids, 4, V, stream); });
        std::printf("  Multi-SM Float4 Argmax (V=59392)        | M=1: %5.2f us (%5.1f GB/s) | M=4: %5.2f us (%5.1f GB/s)\n",
                    ms_am1 * 1000.0, (V * 4.0) / (ms_am1 * 1e6), ms_am4 * 1000.0, (4.0 * V * 4.0) / (ms_am4 * 1e6));
    }

    cudaStreamDestroy(stream);
    return 0;
}
