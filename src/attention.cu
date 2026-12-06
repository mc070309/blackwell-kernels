#include "blackwell/attention.hpp"
#include "blackwell/mxfp8.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace blackwell {

namespace {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float group4_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return v;
}

__device__ __forceinline__ float group4_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}

__device__ __forceinline__ uint32_t pack_f4_e4m3_u32(float a, float b, float c, float d) {
    __nv_fp8x2_e4m3 p0(make_float2(a, b));
    __nv_fp8x2_e4m3 p1(make_float2(c, d));
    return static_cast<uint32_t>(p0.__x) | (static_cast<uint32_t>(p1.__x) << 16);
}

__device__ __forceinline__ uint32_t pack_bf16x2_u32(bf16 a, bf16 b) {
    __nv_bfloat162 p{a, b};
    return *reinterpret_cast<const uint32_t*>(&p);
}

__device__ __forceinline__ uint32_t pack_f2_bf16_u32(float a, float b) {
    __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&p);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ void mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// =============================================================================
// 1. BF16 Exact Online-Softmax FlashAttention (Causal d=128 fallback for M>8)
// =============================================================================
template <int kHeadDim, bool kCausal>
__global__ void bf16_flash_attn_kernel(
    const bf16* __restrict__ q,
    const bf16* __restrict__ k,
    const bf16* __restrict__ v,
    bf16*       __restrict__ out,
    int32_t                  M,
    int32_t                  kv_offset,
    int32_t                  num_heads,
    int32_t                  num_kv_heads,
    float                    attn_scale) {

    const int wid   = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int q_idx = blockIdx.x * 4 + wid;
    const int hq    = blockIdx.y;
    if (q_idx >= M) return;

    const int hkv = hq / (num_heads / num_kv_heads);
    const int kv_len = kCausal ? (kv_offset + q_idx + 1) : M;

    constexpr int kElems = kHeadDim / 32;
    float q_reg[kElems], o_reg[kElems];
    const bf16* q_ptr = q + (static_cast<int64_t>(q_idx) * num_heads + hq) * kHeadDim;
    #pragma unroll
    for (int e = 0; e < kElems; ++e) {
        q_reg[e] = __bfloat162float(q_ptr[lane * kElems + e]) * attn_scale;
        o_reg[e] = 0.0f;
    }

    float m_run = -1e30f, l_run = 0.0f;
    for (int t = 0; t < kv_len; ++t) {
        const bf16* k_ptr = k + (static_cast<int64_t>(t) * num_kv_heads + hkv) * kHeadDim;
        const bf16* v_ptr = v + (static_cast<int64_t>(t) * num_kv_heads + hkv) * kHeadDim;
        float dot = 0.0f;
        #pragma unroll
        for (int e = 0; e < kElems; ++e) {
            dot = fmaf(q_reg[e], __bfloat162float(k_ptr[lane * kElems + e]), dot);
        }
        const float score = warp_sum(dot);
        const float m_new = fmaxf(m_run, score);
        const float alpha = __expf(m_run - m_new);
        const float p     = __expf(score - m_new);
        l_run = l_run * alpha + p;
        #pragma unroll
        for (int e = 0; e < kElems; ++e) {
            o_reg[e] = o_reg[e] * alpha + p * __bfloat162float(v_ptr[lane * kElems + e]);
        }
        m_run = m_new;
    }

    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    bf16* o_ptr = out + (static_cast<int64_t>(q_idx) * num_heads + hq) * kHeadDim;
    #pragma unroll
    for (int e = 0; e < kElems; ++e) {
        o_ptr[lane * kElems + e] = __float2bfloat16_rn(o_reg[e] * inv_l);
    }
}

// =============================================================================
// 2. Tensor Core BF16 FlashAttention (PTX m16n8k16.bf16, d=64 Bidirectional)
// =============================================================================
template <int kHeadDim, int kBc = 64>
__global__ void bf16_mma_flash_attn_kernel(
    const bf16* __restrict__ q,
    const bf16* __restrict__ k,
    const bf16* __restrict__ v,
    bf16*       __restrict__ out,
    int32_t                  M,
    int32_t                  num_heads,
    float                    attn_scale) {

    constexpr int kThreads    = 128;
    constexpr int kBr         = 64;
    constexpr int kDK16       = kHeadDim / 16;
    constexpr int kDN8        = kHeadDim / 8;
    constexpr int kKN8        = kBc / 8;
    constexpr int kKK16       = kBc / 16;
    constexpr int kSmemStride = kHeadDim + 8;

    __shared__ bf16 s_k[kBc * kSmemStride];
    __shared__ bf16 s_v[kBc * kSmemStride];

    const int q_block_start = blockIdx.x * kBr;
    const int head_q        = blockIdx.y;
    if (q_block_start >= M) return;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;

    const int r0 = q_block_start + wid * 16 + gid;
    const int r1 = r0 + 8;
    const bool r0_valid = (r0 < M);
    const bool r1_valid = (r1 < M);

    uint32_t q_frag[kDK16][4];
    const int64_t q_r0_base = (static_cast<int64_t>(r0) * num_heads + head_q) * kHeadDim;
    const int64_t q_r1_base = (static_cast<int64_t>(r1) * num_heads + head_q) * kHeadDim;
    #pragma unroll
    for (int dk = 0; dk < kDK16; ++dk) {
        const int c0 = dk * 16 + tid * 2;
        const int c1 = c0 + 8;
        q_frag[dk][0] = r0_valid ? *reinterpret_cast<const uint32_t*>(q + q_r0_base + c0) : 0u;
        q_frag[dk][1] = r1_valid ? *reinterpret_cast<const uint32_t*>(q + q_r1_base + c0) : 0u;
        q_frag[dk][2] = r0_valid ? *reinterpret_cast<const uint32_t*>(q + q_r0_base + c1) : 0u;
        q_frag[dk][3] = r1_valid ? *reinterpret_cast<const uint32_t*>(q + q_r1_base + c1) : 0u;
    }

    float o_frag[kDN8][4];
    #pragma unroll
    for (int dn = 0; dn < kDN8; ++dn) {
        o_frag[dn][0] = o_frag[dn][1] = o_frag[dn][2] = o_frag[dn][3] = 0.0f;
    }

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    constexpr int kVecPerRow = kHeadDim / 8;
    constexpr int kTotalVecs = kBc * kVecPerRow;

    for (int k_base = 0; k_base < M; k_base += kBc) {
        const int tile_len = min(kBc, M - k_base);
        for (int idx = threadIdx.x; idx < kTotalVecs; idx += kThreads) {
            const int r     = idx / kVecPerRow;
            const int v_col = (idx - r * kVecPerRow) * 8;
            uint4* sk_dst = reinterpret_cast<uint4*>(s_k + r * kSmemStride + v_col);
            uint4* sv_dst = reinterpret_cast<uint4*>(s_v + r * kSmemStride + v_col);
            if (r < tile_len) {
                const int64_t kv_off = (static_cast<int64_t>(k_base + r) * num_heads + head_q) * kHeadDim + v_col;
                *sk_dst = *reinterpret_cast<const uint4*>(k + kv_off);
                *sv_dst = *reinterpret_cast<const uint4*>(v + kv_off);
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                *sk_dst = z; *sv_dst = z;
            }
        }
        __syncthreads();

        float s_frag[kKN8][4];
        #pragma unroll
        for (int kn = 0; kn < kKN8; ++kn) {
            s_frag[kn][0] = s_frag[kn][1] = s_frag[kn][2] = s_frag[kn][3] = 0.0f;
        }

        #pragma unroll
        for (int dk = 0; dk < kDK16; ++dk) {
            const int d0 = dk * 16 + tid * 2;
            const int d1 = d0 + 8;
            #pragma unroll
            for (int kn = 0; kn < kKN8; ++kn) {
                const bf16* kr = s_k + (kn * 8 + gid) * kSmemStride;
                mma_m16n8k16_bf16(
                    s_frag[kn][0], s_frag[kn][1], s_frag[kn][2], s_frag[kn][3],
                    q_frag[dk][0], q_frag[dk][1], q_frag[dk][2], q_frag[dk][3],
                    *reinterpret_cast<const uint32_t*>(kr + d0),
                    *reinterpret_cast<const uint32_t*>(kr + d1),
                    s_frag[kn][0], s_frag[kn][1], s_frag[kn][2], s_frag[kn][3]);
            }
        }

        float m0_tile = -1e30f, m1_tile = -1e30f;
        #pragma unroll
        for (int kn = 0; kn < kKN8; ++kn) {
            const int col0 = k_base + kn * 8 + tid * 2;
            const int col1 = col0 + 1;
            s_frag[kn][0] = (col0 < M) ? (s_frag[kn][0] * attn_scale) : -1e30f;
            s_frag[kn][1] = (col1 < M) ? (s_frag[kn][1] * attn_scale) : -1e30f;
            s_frag[kn][2] = (col0 < M) ? (s_frag[kn][2] * attn_scale) : -1e30f;
            s_frag[kn][3] = (col1 < M) ? (s_frag[kn][3] * attn_scale) : -1e30f;
            m0_tile = fmaxf(m0_tile, fmaxf(s_frag[kn][0], s_frag[kn][1]));
            m1_tile = fmaxf(m1_tile, fmaxf(s_frag[kn][2], s_frag[kn][3]));
        }
        m0_tile = group4_max(m0_tile);
        m1_tile = group4_max(m1_tile);

        const float m0_new = fmaxf(m0, m0_tile);
        const float m1_new = fmaxf(m1, m1_tile);
        const float alpha0 = (m0 > -1e29f) ? __expf(m0 - m0_new) : 1.0f;
        const float alpha1 = (m1 > -1e29f) ? __expf(m1 - m1_new) : 1.0f;

        l0 *= alpha0; l1 *= alpha1;
        #pragma unroll
        for (int dn = 0; dn < kDN8; ++dn) {
            o_frag[dn][0] *= alpha0; o_frag[dn][1] *= alpha0;
            o_frag[dn][2] *= alpha1; o_frag[dn][3] *= alpha1;
        }

        uint32_t p_frag[kKK16][4];
        float l0_tile = 0.0f, l1_tile = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < kKK16; ++kk) {
            const int kn0 = kk * 2, kn1 = kn0 + 1;
            const float p00 = (s_frag[kn0][0] > -1e29f) ? __expf(s_frag[kn0][0] - m0_new) : 0.0f;
            const float p01 = (s_frag[kn0][1] > -1e29f) ? __expf(s_frag[kn0][1] - m0_new) : 0.0f;
            const float p02 = (s_frag[kn1][0] > -1e29f) ? __expf(s_frag[kn1][0] - m0_new) : 0.0f;
            const float p03 = (s_frag[kn1][1] > -1e29f) ? __expf(s_frag[kn1][1] - m0_new) : 0.0f;
            const float p10 = (s_frag[kn0][2] > -1e29f) ? __expf(s_frag[kn0][2] - m1_new) : 0.0f;
            const float p11 = (s_frag[kn0][3] > -1e29f) ? __expf(s_frag[kn0][3] - m1_new) : 0.0f;
            const float p12 = (s_frag[kn1][2] > -1e29f) ? __expf(s_frag[kn1][2] - m1_new) : 0.0f;
            const float p13 = (s_frag[kn1][3] > -1e29f) ? __expf(s_frag[kn1][3] - m1_new) : 0.0f;
            l0_tile += (p00 + p01) + (p02 + p03);
            l1_tile += (p10 + p11) + (p12 + p13);
            p_frag[kk][0] = pack_f2_bf16_u32(p00, p01);
            p_frag[kk][1] = pack_f2_bf16_u32(p10, p11);
            p_frag[kk][2] = pack_f2_bf16_u32(p02, p03);
            p_frag[kk][3] = pack_f2_bf16_u32(p12, p13);
        }
        l0 += group4_sum(l0_tile); l1 += group4_sum(l1_tile);
        m0 = m0_new; m1 = m1_new;

        #pragma unroll
        for (int kk = 0; kk < kKK16; ++kk) {
            const int k0 = kk * 16 + tid * 2;
            #pragma unroll
            for (int dn = 0; dn < kDN8; ++dn) {
                const int d_col = dn * 8 + gid;
                const uint32_t vb0 = pack_bf16x2_u32(
                    s_v[(k0 + 0) * kSmemStride + d_col], s_v[(k0 + 1) * kSmemStride + d_col]);
                const uint32_t vb1 = pack_bf16x2_u32(
                    s_v[(k0 + 8) * kSmemStride + d_col], s_v[(k0 + 9) * kSmemStride + d_col]);
                mma_m16n8k16_bf16(
                    o_frag[dn][0], o_frag[dn][1], o_frag[dn][2], o_frag[dn][3],
                    p_frag[kk][0], p_frag[kk][1], p_frag[kk][2], p_frag[kk][3],
                    vb0, vb1,
                    o_frag[dn][0], o_frag[dn][1], o_frag[dn][2], o_frag[dn][3]);
            }
        }
        __syncthreads();
    }

    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const int64_t o_r0_base = (static_cast<int64_t>(r0) * num_heads + head_q) * kHeadDim;
    const int64_t o_r1_base = (static_cast<int64_t>(r1) * num_heads + head_q) * kHeadDim;
    #pragma unroll
    for (int dn = 0; dn < kDN8; ++dn) {
        const int col = dn * 8 + tid * 2;
        if (r0_valid) {
            *reinterpret_cast<uint32_t*>(out + o_r0_base + col) =
                pack_f2_bf16_u32(o_frag[dn][0] * inv_l0, o_frag[dn][1] * inv_l0);
        }
        if (r1_valid) {
            *reinterpret_cast<uint32_t*>(out + o_r1_base + col) =
                pack_f2_bf16_u32(o_frag[dn][2] * inv_l1, o_frag[dn][3] * inv_l1);
        }
    }
}

// =============================================================================
// 3. Blackwell Native m16n8k32.e4m3 FP8 FlashAttention -> Direct MXFP8 Output!
// =============================================================================
template <int kHeadDim, bool kCausal, int kBc = 64>
__global__ void fp8_flash_attn_mxfp8_out_kernel(
    const fp8_e4m3* __restrict__ q,
    const fp8_e4m3* __restrict__ k,
    const fp8_e4m3* __restrict__ v,
    const float*    __restrict__ q_scale,
    const float*    __restrict__ k_scale,
    const float*    __restrict__ v_scale,
    fp8_e4m3*       __restrict__ out_fp8,
    uint8_t*        __restrict__ out_sf,
    int32_t                      q_len,
    int32_t                      kv_len,
    int32_t                      kv_offset,
    int32_t                      num_heads,
    int32_t                      num_kv_heads,
    float                        attn_scale) {

    constexpr int kThreads    = 128;
    constexpr int kBr         = 64;
    constexpr int kDK32       = kHeadDim / 32;
    constexpr int kDN8        = kHeadDim / 8;
    constexpr int kKN8        = kBc / 8;
    constexpr int kKK32       = kBc / 32;
    constexpr int kSmemStride = kHeadDim + 16;
    constexpr int kVtStride   = kBc + 4; // 4-byte aligned, bank-conflict free MMA-packed V transpose

    __shared__ alignas(16) fp8_e4m3 s_k[kBc * kSmemStride];
    __shared__ alignas(16) fp8_e4m3 s_vt[kHeadDim * kVtStride];
    __shared__ float    s_ks[kBc];
    __shared__ float    s_vs[kBc];

    const int q_block_start = blockIdx.x * kBr;
    const int head_q        = blockIdx.y;
    const int batch_idx     = blockIdx.z;
    if (q_block_start >= q_len) return;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;

    const int r0 = q_block_start + wid * 16 + gid;
    const int r1 = r0 + 8;
    const bool r0_valid = (r0 < q_len);
    const bool r1_valid = (r1 < q_len);

    const int head_kv = head_q / (num_heads / num_kv_heads);
    const int64_t q_tok_off = static_cast<int64_t>(batch_idx) * q_len;
    const int64_t k_tok_off = static_cast<int64_t>(batch_idx) * kv_len;
    const fp8_e4m3* q_b  = q + q_tok_off * num_heads * kHeadDim;
    const fp8_e4m3* k_b  = k + k_tok_off * num_kv_heads * kHeadDim;
    const fp8_e4m3* v_b  = v + k_tok_off * num_kv_heads * kHeadDim;
    const float*    qs_b = q_scale + q_tok_off * num_heads;
    const float*    ks_b = k_scale + k_tok_off * num_kv_heads;
    const float*    vs_b = v_scale + k_tok_off * num_kv_heads;

    const float sq0 = (r0_valid ? qs_b[static_cast<int64_t>(r0) * num_heads + head_q] : 0.0f) * attn_scale;
    const float sq1 = (r1_valid ? qs_b[static_cast<int64_t>(r1) * num_heads + head_q] : 0.0f) * attn_scale;

    uint32_t q_frag[kDK32][4];
    const int64_t q_r0_base = (static_cast<int64_t>(r0) * num_heads + head_q) * kHeadDim;
    const int64_t q_r1_base = (static_cast<int64_t>(r1) * num_heads + head_q) * kHeadDim;
    #pragma unroll
    for (int dk = 0; dk < kDK32; ++dk) {
        const int c0 = dk * 32 + tid * 4;
        const int c1 = c0 + 16;
        q_frag[dk][0] = r0_valid ? *reinterpret_cast<const uint32_t*>(q_b + q_r0_base + c0) : 0u;
        q_frag[dk][1] = r1_valid ? *reinterpret_cast<const uint32_t*>(q_b + q_r1_base + c0) : 0u;
        q_frag[dk][2] = r0_valid ? *reinterpret_cast<const uint32_t*>(q_b + q_r0_base + c1) : 0u;
        q_frag[dk][3] = r1_valid ? *reinterpret_cast<const uint32_t*>(q_b + q_r1_base + c1) : 0u;
    }

    float o_frag[kDN8][4];
    #pragma unroll
    for (int dn = 0; dn < kDN8; ++dn) o_frag[dn][0] = o_frag[dn][1] = o_frag[dn][2] = o_frag[dn][3] = 0.0f;

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float v_scale_run = 0.0f;

    const int kv_end = kCausal ? min(kv_offset + q_len, kv_offset + q_block_start + kBr) : kv_len;
    constexpr int kVecPerRow = kHeadDim / 16;
    constexpr int kTotalVecs = kBc * kVecPerRow;

    for (int k_base = 0; k_base < kv_end; k_base += kBc) {
        const int tile_len = min(kBc, kv_end - k_base);
        for (int idx = threadIdx.x; idx < kTotalVecs; idx += kThreads) {
            const int r     = idx / kVecPerRow;
            const int v_col = (idx - r * kVecPerRow) * 16;
            const int dst_k = (r & 0x30) | ((r & 6) << 1) | ((r & 8) >> 2) | (r & 1);
            uint4* sk_dst = reinterpret_cast<uint4*>(s_k + r * kSmemStride + v_col);
            uint4 kv_v = make_uint4(0u, 0u, 0u, 0u);
            if (r < tile_len) {
                const int64_t kv_off = (static_cast<int64_t>(k_base + r) * num_kv_heads + head_kv) * kHeadDim + v_col;
                *sk_dst = *reinterpret_cast<const uint4*>(k_b + kv_off);
                kv_v    = *reinterpret_cast<const uint4*>(v_b + kv_off);
            } else {
                *sk_dst = kv_v;
            }
            const fp8_e4m3* vb = reinterpret_cast<const fp8_e4m3*>(&kv_v);
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                s_vt[(v_col + c) * kVtStride + dst_k] = vb[c];
            }
        }
        if (threadIdx.x < kBc) {
            const int r = threadIdx.x;
            if (r < tile_len) {
                const int64_t h_idx = static_cast<int64_t>(k_base + r) * num_kv_heads + head_kv;
                s_ks[r] = ks_b[h_idx];
                s_vs[r] = vs_b[h_idx];
            } else {
                s_ks[r] = 0.0f; s_vs[r] = 0.0f;
            }
        }
        __syncthreads();

        float s_frag[kKN8][4];
        #pragma unroll
        for (int kn = 0; kn < kKN8; ++kn) s_frag[kn][0] = s_frag[kn][1] = s_frag[kn][2] = s_frag[kn][3] = 0.0f;

        #pragma unroll
        for (int dk = 0; dk < kDK32; ++dk) {
            const int d0 = dk * 32 + tid * 4;
            const int d1 = d0 + 16;
            #pragma unroll
            for (int kn = 0; kn < kKN8; ++kn) {
                const fp8_e4m3* kr = s_k + (kn * 8 + gid) * kSmemStride;
                mma_m16n8k32_e4m3(
                    s_frag[kn][0], s_frag[kn][1], s_frag[kn][2], s_frag[kn][3],
                    q_frag[dk][0], q_frag[dk][1], q_frag[dk][2], q_frag[dk][3],
                    *reinterpret_cast<const uint32_t*>(kr + d0),
                    *reinterpret_cast<const uint32_t*>(kr + d1),
                    s_frag[kn][0], s_frag[kn][1], s_frag[kn][2], s_frag[kn][3]);
            }
        }

        const int lim0 = kCausal ? (kv_offset + r0) : (kv_end - 1);
        const int lim1 = kCausal ? (kv_offset + r1) : (kv_end - 1);
        float m0_tile = -1e30f, m1_tile = -1e30f;
        #pragma unroll
        for (int kn = 0; kn < kKN8; ++kn) {
            const int c0 = kn * 8 + tid * 2;
            const int col0 = k_base + c0;
            const int col1 = col0 + 1;
            s_frag[kn][0] = (col0 < kv_end && col0 <= lim0) ? (s_frag[kn][0] * sq0 * s_ks[c0])     : -1e30f;
            s_frag[kn][1] = (col1 < kv_end && col1 <= lim0) ? (s_frag[kn][1] * sq0 * s_ks[c0 + 1]) : -1e30f;
            s_frag[kn][2] = (col0 < kv_end && col0 <= lim1) ? (s_frag[kn][2] * sq1 * s_ks[c0])     : -1e30f;
            s_frag[kn][3] = (col1 < kv_end && col1 <= lim1) ? (s_frag[kn][3] * sq1 * s_ks[c0 + 1]) : -1e30f;
            m0_tile = fmaxf(m0_tile, fmaxf(s_frag[kn][0], s_frag[kn][1]));
            m1_tile = fmaxf(m1_tile, fmaxf(s_frag[kn][2], s_frag[kn][3]));
        }
        m0_tile = group4_max(m0_tile);
        m1_tile = group4_max(m1_tile);

        float vs_local = 0.0f;
        #pragma unroll
        for (int r = lane; r < kBc; r += 32) vs_local = fmaxf(vs_local, s_vs[r]);
        const float v_scale_tile = fmaxf(warp_max(vs_local), 1e-12f);
        const float v_scale_new  = fmaxf(v_scale_run, v_scale_tile);
        const float v_ratio      = (v_scale_run > 0.0f) ? (v_scale_run / v_scale_new) : 0.0f;
        const float inv_vs_new   = 448.0f / v_scale_new;

        const float m0_new = fmaxf(m0, m0_tile);
        const float m1_new = fmaxf(m1, m1_tile);
        const float alpha0 = (m0 > -1e29f && m0_new > -1e29f) ? __expf(m0 - m0_new) : 1.0f;
        const float alpha1 = (m1 > -1e29f && m1_new > -1e29f) ? __expf(m1 - m1_new) : 1.0f;
        const float os0 = alpha0 * v_ratio, os1 = alpha1 * v_ratio;

        l0 *= alpha0; l1 *= alpha1;
        #pragma unroll
        for (int dn = 0; dn < kDN8; ++dn) {
            o_frag[dn][0] *= os0; o_frag[dn][1] *= os0;
            o_frag[dn][2] *= os1; o_frag[dn][3] *= os1;
        }

        uint32_t p_frag[kKK32][4];
        float l0_tile = 0.0f, l1_tile = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < kKK32; ++kk) {
            const int kn0 = kk * 4, kn1 = kn0 + 1, kn2 = kn0 + 2, kn3 = kn0 + 3;
            const int c0  = kk * 32 + tid * 2;
            const float vs0 = s_vs[c0] * inv_vs_new,      vs1 = s_vs[c0 + 1] * inv_vs_new;
            const float vs2 = s_vs[c0 + 8] * inv_vs_new,  vs3 = s_vs[c0 + 9] * inv_vs_new;
            const float vs4 = s_vs[c0 + 16] * inv_vs_new, vs5 = s_vs[c0 + 17] * inv_vs_new;
            const float vs6 = s_vs[c0 + 24] * inv_vs_new, vs7 = s_vs[c0 + 25] * inv_vs_new;

            const float p00 = (s_frag[kn0][0] > -1e29f) ? __expf(s_frag[kn0][0] - m0_new) : 0.0f;
            const float p01 = (s_frag[kn0][1] > -1e29f) ? __expf(s_frag[kn0][1] - m0_new) : 0.0f;
            const float p02 = (s_frag[kn1][0] > -1e29f) ? __expf(s_frag[kn1][0] - m0_new) : 0.0f;
            const float p03 = (s_frag[kn1][1] > -1e29f) ? __expf(s_frag[kn1][1] - m0_new) : 0.0f;
            const float p04 = (s_frag[kn2][0] > -1e29f) ? __expf(s_frag[kn2][0] - m0_new) : 0.0f;
            const float p05 = (s_frag[kn2][1] > -1e29f) ? __expf(s_frag[kn2][1] - m0_new) : 0.0f;
            const float p06 = (s_frag[kn3][0] > -1e29f) ? __expf(s_frag[kn3][0] - m0_new) : 0.0f;
            const float p07 = (s_frag[kn3][1] > -1e29f) ? __expf(s_frag[kn3][1] - m0_new) : 0.0f;

            const float p10 = (s_frag[kn0][2] > -1e29f) ? __expf(s_frag[kn0][2] - m1_new) : 0.0f;
            const float p11 = (s_frag[kn0][3] > -1e29f) ? __expf(s_frag[kn0][3] - m1_new) : 0.0f;
            const float p12 = (s_frag[kn1][2] > -1e29f) ? __expf(s_frag[kn1][2] - m1_new) : 0.0f;
            const float p13 = (s_frag[kn1][3] > -1e29f) ? __expf(s_frag[kn1][3] - m1_new) : 0.0f;
            const float p14 = (s_frag[kn2][2] > -1e29f) ? __expf(s_frag[kn2][2] - m1_new) : 0.0f;
            const float p15 = (s_frag[kn2][3] > -1e29f) ? __expf(s_frag[kn2][3] - m1_new) : 0.0f;
            const float p16 = (s_frag[kn3][2] > -1e29f) ? __expf(s_frag[kn3][2] - m1_new) : 0.0f;
            const float p17 = (s_frag[kn3][3] > -1e29f) ? __expf(s_frag[kn3][3] - m1_new) : 0.0f;

            l0_tile += ((p00 + p01) + (p02 + p03)) + ((p04 + p05) + (p06 + p07));
            l1_tile += ((p10 + p11) + (p12 + p13)) + ((p14 + p15) + (p16 + p17));

            p_frag[kk][0] = pack_f4_e4m3_u32(p00 * vs0, p01 * vs1, p02 * vs2, p03 * vs3);
            p_frag[kk][1] = pack_f4_e4m3_u32(p10 * vs0, p11 * vs1, p12 * vs2, p13 * vs3);
            p_frag[kk][2] = pack_f4_e4m3_u32(p04 * vs4, p05 * vs5, p06 * vs6, p07 * vs7);
            p_frag[kk][3] = pack_f4_e4m3_u32(p14 * vs4, p15 * vs5, p16 * vs6, p17 * vs7);
        }
        l0 += group4_sum(l0_tile); l1 += group4_sum(l1_tile);
        m0 = m0_new; m1 = m1_new;
        v_scale_run = v_scale_new;

        #pragma unroll
        for (int kk = 0; kk < kKK32; ++kk) {
            const int k_off0 = kk * 32 + tid * 4;
            const int k_off1 = k_off0 + 16;
            #pragma unroll
            for (int dn = 0; dn < kDN8; ++dn) {
                const int d_col = dn * 8 + gid;
                const fp8_e4m3* vr = s_vt + d_col * kVtStride;
                const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(vr + k_off0);
                const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(vr + k_off1);
                mma_m16n8k32_e4m3(
                    o_frag[dn][0], o_frag[dn][1], o_frag[dn][2], o_frag[dn][3],
                    p_frag[kk][0], p_frag[kk][1], p_frag[kk][2], p_frag[kk][3],
                    vb0, vb1,
                    o_frag[dn][0], o_frag[dn][1], o_frag[dn][2], o_frag[dn][3]);
            }
        }
        __syncthreads();
    }

    const float out_s0 = (l0 > 0.0f) ? (v_scale_run / (448.0f * l0)) : 0.0f;
    const float out_s1 = (l1 > 0.0f) ? (v_scale_run / (448.0f * l1)) : 0.0f;
    const int32_t g_r0 = batch_idx * q_len + r0;
    const int32_t g_r1 = batch_idx * q_len + r1;
    const int64_t o_r0_base = (static_cast<int64_t>(g_r0) * num_heads + head_q) * kHeadDim;
    const int64_t o_r1_base = (static_cast<int64_t>(g_r1) * num_heads + head_q) * kHeadDim;

    const int32_t k_tiles = ((num_heads * kHeadDim) / 32 + 3) / 4;
    const int32_t kb_head = (head_q * kHeadDim) / 32;
    #pragma unroll
    for (int kb_l = 0; kb_l < kDN8 / 4; ++kb_l) {
        const int dn0 = kb_l * 4;
        float v0[8], v1[8];
        float amax0 = 0.0f, amax1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            v0[2 * j]     = o_frag[dn0 + j][0] * out_s0;
            v0[2 * j + 1] = o_frag[dn0 + j][1] * out_s0;
            v1[2 * j]     = o_frag[dn0 + j][2] * out_s1;
            v1[2 * j + 1] = o_frag[dn0 + j][3] * out_s1;
            amax0 = fmaxf(amax0, fmaxf(fabsf(v0[2 * j]), fabsf(v0[2 * j + 1])));
            amax1 = fmaxf(amax1, fmaxf(fabsf(v1[2 * j]), fabsf(v1[2 * j + 1])));
        }
        const uint8_t e0 = mxfp8_amax_to_ue8m0(group4_max(amax0));
        const uint8_t e1 = mxfp8_amax_to_ue8m0(group4_max(amax1));
        const float inv0 = mxfp8_ue8m0_to_inv_scale(e0);
        const float inv1 = mxfp8_ue8m0_to_inv_scale(e1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = (dn0 + j) * 8 + tid * 2;
            if (r0_valid) {
                *reinterpret_cast<uint16_t*>(out_fp8 + o_r0_base + col) =
                    __nv_fp8x2_e4m3(make_float2(v0[2 * j] * inv0, v0[2 * j + 1] * inv0)).__x;
            }
            if (r1_valid) {
                *reinterpret_cast<uint16_t*>(out_fp8 + o_r1_base + col) =
                    __nv_fp8x2_e4m3(make_float2(v1[2 * j] * inv1, v1[2 * j + 1] * inv1)).__x;
            }
        }
        if (tid == 0) {
            if (r0_valid) out_sf[mxfp8_sf_offset(g_r0, kb_head + kb_l, k_tiles)] = e0;
            if (r1_valid) out_sf[mxfp8_sf_offset(g_r1, kb_head + kb_l, k_tiles)] = e1;
        }
    }
}

__global__ void quantize_heads_bf16_to_fp8_kernel(
    const bf16* __restrict__ src,
    fp8_e4m3*   __restrict__ dst,
    float*      __restrict__ scale_out,
    int32_t                  num_heads,
    int32_t                  head_dim) {
    const int tok  = blockIdx.x;
    const int h    = blockIdx.y;
    const int lane = threadIdx.x;
    const int64_t h_idx = static_cast<int64_t>(tok) * num_heads + h;
    const bf16* sp = src + h_idx * head_dim;
    fp8_e4m3*   dp = dst + h_idx * head_dim;

    float lmax = 0.0f;
    for (int i = lane; i < head_dim; i += 32) lmax = fmaxf(lmax, fabsf(__bfloat162float(sp[i])));
    const float scale = fmaxf(warp_max(lmax) / 448.0f, 1e-12f);
    const float inv_s = 1.0f / scale;
    if (lane == 0) scale_out[h_idx] = scale;
    for (int i = lane; i < head_dim; i += 32) {
        dp[i] = fp8_e4m3(fminf(fmaxf(__bfloat162float(sp[i]) * inv_s, -448.0f), 448.0f));
    }
}

// =============================================================================
// 4. Register-Only Zero-SMEM Split-KV FlashDecoding (d=128 GQA, M=1..8)
//    - kMaxSplits = 32 -> 8 * 32 = 256 blocks for full GDDR7 saturation!
//    - For GQA 2:1 (Hq = 2*Hkv), M=1..4: 1 warp holds all 2*M queries in compact
//      uint2 registers, reading K/V strictly ONCE from GDDR7 (8x reuse at M=4!).
//    - Split into branchless bulk loop (t < kv_offset) + tiny causal tail.
//    - 100% static CUDA Graph compatible via device-side `dev_kv_offset`!
// =============================================================================
constexpr int kMaxSplits = 32;

template <int kM, int kWarps>
__global__ void flash_decoding_reg_gqa2_kernel(
    const bf16*    __restrict__ q,
    const bf16*    __restrict__ k_cache,
    const bf16*    __restrict__ v_cache,
    float*         __restrict__ scratch,
    int32_t                     kv_offset_imm,
    const int32_t* __restrict__ dev_kv_offset,
    int32_t                     num_kv_heads,
    int32_t                     num_splits,
    float                       attn_scale) {

    static_assert(kWarps == 1 || kWarps == 2, "kWarps must be 1 or 2");
    constexpr int kQPerWarp = (kWarps == 1) ? (2 * kM) : kM;

    const int hkv  = blockIdx.x;
    const int sp   = blockIdx.y;
    const int wid  = (kWarps == 1) ? 0 : (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int num_heads = num_kv_heads * 2;

    const int32_t kv_offset = (dev_kv_offset != nullptr) ? *dev_kv_offset : kv_offset_imm;
    const int32_t max_kv    = kv_offset + kM;
    const int32_t chunk     = (max_kv + num_splits - 1) / num_splits;
    const int32_t t0        = sp * chunk;
    const int32_t t1        = min(max_kv, t0 + chunk);

    if (t0 >= t1) {
        if (lane == 0) {
            #pragma unroll
            for (int u = 0; u < kQPerWarp; ++u) {
                const int m_idx = (kWarps == 1) ? (u >> 1) : u;
                const int hq    = (kWarps == 1) ? (hkv * 2 + (u & 1)) : (hkv * 2 + wid);
                float* slot = scratch + ((static_cast<int64_t>(m_idx) * num_heads + hq) * num_splits + sp) * 130;
                slot[0] = -1e30f;
                slot[1] = 0.0f;
            }
        }
        return;
    }

    uint2 q_raw[kQPerWarp];
    float o0[kQPerWarp], o1[kQPerWarp], o2[kQPerWarp], o3[kQPerWarp];
    float m_run[kQPerWarp], l_run[kQPerWarp];

    #pragma unroll
    for (int u = 0; u < kQPerWarp; ++u) {
        const int m_idx = (kWarps == 1) ? (u >> 1) : u;
        const int hq    = (kWarps == 1) ? (hkv * 2 + (u & 1)) : (hkv * 2 + wid);
        const bf16* q_ptr = q + (static_cast<int64_t>(m_idx) * num_heads + hq) * 128 + lane * 4;
        q_raw[u] = __ldg(reinterpret_cast<const uint2*>(q_ptr));
        o0[u] = o1[u] = o2[u] = o3[u] = 0.0f;
        m_run[u] = -1e30f;
        l_run[u] = 0.0f;
    }

    const int64_t kv_stride = static_cast<int64_t>(num_kv_heads) * 128;
    const int64_t head_off  = static_cast<int64_t>(hkv) * 128 + lane * 4;

    const int32_t t_bulk_end = min(t1, kv_offset);
    for (int32_t t = t0; t < t_bulk_end; ++t) {
        const int64_t kv_off = static_cast<int64_t>(t) * kv_stride + head_off;
        const uint2 rk = __ldg(reinterpret_cast<const uint2*>(k_cache + kv_off));
        const uint2 rv = __ldg(reinterpret_cast<const uint2*>(v_cache + kv_off));
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&rk);
        const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&rv);
        const float2 k01 = __bfloat1622float2(kp[0]), k23 = __bfloat1622float2(kp[1]);
        const float2 v01 = __bfloat1622float2(vp[0]), v23 = __bfloat1622float2(vp[1]);

        #pragma unroll
        for (int u = 0; u < kQPerWarp; ++u) {
            const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&q_raw[u]);
            const float2 q01 = __bfloat1622float2(qp[0]);
            const float2 q23 = __bfloat1622float2(qp[1]);
            const float dot = fmaf(q01.x, k01.x, fmaf(q01.y, k01.y, fmaf(q23.x, k23.x, q23.y * k23.y)));
            const float score = warp_sum(dot) * attn_scale;
            const float m_new = fmaxf(m_run[u], score);
            const float alpha = __expf(m_run[u] - m_new);
            const float p     = __expf(score - m_new);
            l_run[u] = l_run[u] * alpha + p;
            o0[u] = fmaf(o0[u], alpha, p * v01.x);
            o1[u] = fmaf(o1[u], alpha, p * v01.y);
            o2[u] = fmaf(o2[u], alpha, p * v23.x);
            o3[u] = fmaf(o3[u], alpha, p * v23.y);
            m_run[u] = m_new;
        }
    }

    for (int32_t t = max(t0, kv_offset); t < t1; ++t) {
        const int64_t kv_off = static_cast<int64_t>(t) * kv_stride + head_off;
        const uint2 rk = __ldg(reinterpret_cast<const uint2*>(k_cache + kv_off));
        const uint2 rv = __ldg(reinterpret_cast<const uint2*>(v_cache + kv_off));
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&rk);
        const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&rv);
        const float2 k01 = __bfloat1622float2(kp[0]), k23 = __bfloat1622float2(kp[1]);
        const float2 v01 = __bfloat1622float2(vp[0]), v23 = __bfloat1622float2(vp[1]);

        #pragma unroll
        for (int u = 0; u < kQPerWarp; ++u) {
            const int m_idx = (kWarps == 1) ? (u >> 1) : u;
            if (t <= kv_offset + m_idx) {
                const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&q_raw[u]);
                const float2 q01 = __bfloat1622float2(qp[0]);
                const float2 q23 = __bfloat1622float2(qp[1]);
                const float dot = fmaf(q01.x, k01.x, fmaf(q01.y, k01.y, fmaf(q23.x, k23.x, q23.y * k23.y)));
                const float score = warp_sum(dot) * attn_scale;
                const float m_new = fmaxf(m_run[u], score);
                const float alpha = __expf(m_run[u] - m_new);
                const float p     = __expf(score - m_new);
                l_run[u] = l_run[u] * alpha + p;
                o0[u] = fmaf(o0[u], alpha, p * v01.x);
                o1[u] = fmaf(o1[u], alpha, p * v01.y);
                o2[u] = fmaf(o2[u], alpha, p * v23.x);
                o3[u] = fmaf(o3[u], alpha, p * v23.y);
                m_run[u] = m_new;
            }
        }
    }

    #pragma unroll
    for (int u = 0; u < kQPerWarp; ++u) {
        const int m_idx = (kWarps == 1) ? (u >> 1) : u;
        const int hq    = (kWarps == 1) ? (hkv * 2 + (u & 1)) : (hkv * 2 + wid);
        float* slot = scratch + ((static_cast<int64_t>(m_idx) * num_heads + hq) * num_splits + sp) * 130;
        if (lane == 0) { slot[0] = m_run[u]; slot[1] = l_run[u]; }
        slot[2 + lane * 4 + 0] = o0[u];
        slot[2 + lane * 4 + 1] = o1[u];
        slot[2 + lane * 4 + 2] = o2[u];
        slot[2 + lane * 4 + 3] = o3[u];
    }
}

__global__ void flash_decoding_split_kernel(
    const bf16*    __restrict__ q,
    const bf16*    __restrict__ k_cache,
    const bf16*    __restrict__ v_cache,
    float*         __restrict__ scratch,
    int32_t                     M,
    int32_t                     kv_offset_imm,
    const int32_t* __restrict__ dev_kv_offset,
    int32_t                     num_heads,
    int32_t                     num_kv_heads,
    int32_t                     num_splits,
    float                       attn_scale) {

    const int q_idx = blockIdx.x;
    const int hq    = blockIdx.y;
    const int sp    = blockIdx.z;
    const int lane  = threadIdx.x;

    const int32_t kv_offset = (dev_kv_offset != nullptr) ? *dev_kv_offset : kv_offset_imm;
    const int hkv    = hq / (num_heads / num_kv_heads);
    const int kv_len = kv_offset + q_idx + 1;
    const int chunk  = (kv_len + num_splits - 1) / num_splits;
    const int t0     = sp * chunk;
    const int t1     = min(kv_len, t0 + chunk);

    float* out_slot = scratch + ((static_cast<int64_t>(q_idx) * num_heads + hq) * num_splits + sp) * 130;
    if (t0 >= t1) {
        if (lane == 0) { out_slot[0] = -1e30f; out_slot[1] = 0.0f; }
        return;
    }

    const bf16* q_ptr = q + (static_cast<int64_t>(q_idx) * num_heads + hq) * 128;
    const uint2 rq = *reinterpret_cast<const uint2*>(q_ptr + lane * 4);
    const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&rq);
    float2 q01 = __bfloat1622float2(qp[0]), q23 = __bfloat1622float2(qp[1]);
    q01.x *= attn_scale; q01.y *= attn_scale; q23.x *= attn_scale; q23.y *= attn_scale;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m_run = -1e30f, l_run = 0.0f;

    for (int t = t0; t < t1; ++t) {
        const int64_t kv_off = (static_cast<int64_t>(t) * num_kv_heads + hkv) * 128 + lane * 4;
        const uint2 rk = *reinterpret_cast<const uint2*>(k_cache + kv_off);
        const uint2 rv = *reinterpret_cast<const uint2*>(v_cache + kv_off);
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&rk);
        const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&rv);
        float2 k01 = __bfloat1622float2(kp[0]), k23 = __bfloat1622float2(kp[1]);
        float2 v01 = __bfloat1622float2(vp[0]), v23 = __bfloat1622float2(vp[1]);

        float dot = fmaf(q01.x, k01.x, fmaf(q01.y, k01.y, fmaf(q23.x, k23.x, q23.y * k23.y)));
        const float score = warp_sum(dot);
        const float m_new = fmaxf(m_run, score);
        const float alpha = __expf(m_run - m_new);
        const float p     = __expf(score - m_new);
        l_run = l_run * alpha + p;
        o0 = o0 * alpha + p * v01.x;
        o1 = o1 * alpha + p * v01.y;
        o2 = o2 * alpha + p * v23.x;
        o3 = o3 * alpha + p * v23.y;
        m_run = m_new;
    }

    if (lane == 0) { out_slot[0] = m_run; out_slot[1] = l_run; }
    out_slot[2 + lane * 4 + 0] = o0;
    out_slot[2 + lane * 4 + 1] = o1;
    out_slot[2 + lane * 4 + 2] = o2;
    out_slot[2 + lane * 4 + 3] = o3;
}

__global__ void flash_decoding_merge_kernel(
    const float* __restrict__ scratch,
    bf16*        __restrict__ out,
    int32_t                   num_heads,
    int32_t                   num_splits) {

    const int q_idx = blockIdx.x;
    const int hq    = blockIdx.y;
    const int lane  = threadIdx.x;

    const float* base = scratch + (static_cast<int64_t>(q_idx) * num_heads + hq) * num_splits * 130;
    float m_max = -1e30f;
    for (int sp = 0; sp < num_splits; ++sp) m_max = fmaxf(m_max, base[sp * 130]);

    float l_tot = 0.0f, o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
        const float* slot = base + sp * 130;
        const float l_sp = slot[1];
        if (l_sp <= 0.0f) continue;
        const float w = __expf(slot[0] - m_max);
        l_tot += l_sp * w;
        o0 += slot[2 + lane * 4 + 0] * w;
        o1 += slot[2 + lane * 4 + 1] * w;
        o2 += slot[2 + lane * 4 + 2] * w;
        o3 += slot[2 + lane * 4 + 3] * w;
    }

    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    bf16* dst = out + (static_cast<int64_t>(q_idx) * num_heads + hq) * 128 + lane * 4;
    __nv_bfloat162 p0 = __floats2bfloat162_rn(o0 * inv_l, o1 * inv_l);
    __nv_bfloat162 p1 = __floats2bfloat162_rn(o2 * inv_l, o3 * inv_l);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&p0);
    u.y = *reinterpret_cast<const uint32_t*>(&p1);
    *reinterpret_cast<uint2*>(dst) = u;
}

} // namespace

void launch_bidir_flash_attn_bf16(
    const bf16* q, const bf16* k, const bf16* v, bf16* out,
    int32_t num_tokens, int32_t num_heads, int32_t head_dim, float attn_scale, cudaStream_t stream) {
    if (num_tokens <= 0) return;
    if (head_dim != 64) throw std::invalid_argument("launch_bidir_flash_attn_bf16 expects head_dim == 64");
    dim3 grid((num_tokens + 63) / 64, num_heads);
    bf16_mma_flash_attn_kernel<64, 64><<<grid, 128, 0, stream>>>(q, k, v, out, num_tokens, num_heads, attn_scale);
    BK_CUDA_CHECK(cudaGetLastError());
}

void launch_bidir_flash_attn_fp8_mxfp8_out(
    const fp8_e4m3* q, const fp8_e4m3* k, const fp8_e4m3* v,
    const float* q_scale, const float* k_scale, const float* v_scale,
    fp8_e4m3* out_fp8, uint8_t* out_sf,
    int32_t num_tokens, int32_t padded_tokens, int32_t num_heads, int32_t head_dim,
    float attn_scale, cudaStream_t stream) {
    if (num_tokens <= 0) return;
    if (head_dim != 64) throw std::invalid_argument("launch_bidir_flash_attn_fp8_mxfp8_out expects head_dim == 64");
    dim3 grid((num_tokens + 63) / 64, num_heads, 1);
    fp8_flash_attn_mxfp8_out_kernel<64, false, 64><<<grid, 128, 0, stream>>>(
        q, k, v, q_scale, k_scale, v_scale, out_fp8, out_sf,
        num_tokens, num_tokens, 0, num_heads, num_heads, attn_scale);
    BK_CUDA_CHECK(cudaGetLastError());
    if (padded_tokens > num_tokens) {
        launch_mxfp8_zero_pad_rows(out_fp8, out_sf, num_tokens, padded_tokens, num_heads * head_dim, stream);
    }
}

void launch_rect_flash_attn_d64_fp8_mxfp8_out(
    const fp8_e4m3* q, const fp8_e4m3* k, const fp8_e4m3* v,
    const float* q_scale, const float* k_scale, const float* v_scale,
    fp8_e4m3* out_fp8, uint8_t* out_sf,
    int32_t B, int32_t q_len, int32_t kv_len, int32_t padded_M, int32_t num_heads,
    float attn_scale, cudaStream_t stream) {
    if (B <= 0 || q_len <= 0 || kv_len <= 0) return;
    dim3 grid((q_len + 63) / 64, num_heads, B);
    fp8_flash_attn_mxfp8_out_kernel<64, false, 64><<<grid, 128, 0, stream>>>(
        q, k, v, q_scale, k_scale, v_scale, out_fp8, out_sf,
        q_len, kv_len, 0, num_heads, num_heads, attn_scale);
    BK_CUDA_CHECK(cudaGetLastError());
    const int32_t M = B * q_len;
    if (padded_M > M) {
        launch_mxfp8_zero_pad_rows(out_fp8, out_sf, M, padded_M, num_heads * 64, stream);
    }
}

void launch_causal_gqa_bf16(
    const bf16* q, const bf16* k_cache, const bf16* v_cache, bf16* out, float* split_scratch,
    int32_t M, int32_t kv_offset, int32_t num_heads, int32_t num_kv_heads, int32_t head_dim,
    float attn_scale, cudaStream_t stream, const int32_t* dev_kv_offset) {
    if (M <= 0) return;
    if (head_dim != 128) throw std::invalid_argument("launch_causal_gqa_bf16 expects head_dim == 128");

    const bool use_split = (M <= 8) && (split_scratch != nullptr) &&
                           (dev_kv_offset != nullptr || (kv_offset + M) >= 64);
    if (use_split) {
        const int32_t num_splits = (dev_kv_offset != nullptr)
            ? kMaxSplits
            : std::min(kMaxSplits, std::max(1, (kv_offset + M) / 64));

        if (num_heads == 2 * num_kv_heads) {
            dim3 g1(num_kv_heads, num_splits);
            if      (M == 1) flash_decoding_reg_gqa2_kernel<1, 1><<<g1, 32, 0, stream>>>(q, k_cache, v_cache, split_scratch, kv_offset, dev_kv_offset, num_kv_heads, num_splits, attn_scale);
            else if (M == 2) flash_decoding_reg_gqa2_kernel<2, 1><<<g1, 32, 0, stream>>>(q, k_cache, v_cache, split_scratch, kv_offset, dev_kv_offset, num_kv_heads, num_splits, attn_scale);
            else if (M == 3) flash_decoding_reg_gqa2_kernel<3, 1><<<g1, 32, 0, stream>>>(q, k_cache, v_cache, split_scratch, kv_offset, dev_kv_offset, num_kv_heads, num_splits, attn_scale);
            else if (M == 4) flash_decoding_reg_gqa2_kernel<4, 1><<<g1, 32, 0, stream>>>(q, k_cache, v_cache, split_scratch, kv_offset, dev_kv_offset, num_kv_heads, num_splits, attn_scale);
            else if (M == 5) flash_decoding_reg_gqa2_kernel<5, 2><<<g1, 64, 0, stream>>>(q, k_cache, v_cache, split_scratch, kv_offset, dev_kv_offset, num_kv_heads, num_splits, attn_scale);
            else if (M == 6) flash_decoding_reg_gqa2_kernel<6, 2><<<g1, 64, 0, stream>>>(q, k_cache, v_cache, split_scratch, kv_offset, dev_kv_offset, num_kv_heads, num_splits, attn_scale);
            else if (M == 7) flash_decoding_reg_gqa2_kernel<7, 2><<<g1, 64, 0, stream>>>(q, k_cache, v_cache, split_scratch, kv_offset, dev_kv_offset, num_kv_heads, num_splits, attn_scale);
            else             flash_decoding_reg_gqa2_kernel<8, 2><<<g1, 64, 0, stream>>>(q, k_cache, v_cache, split_scratch, kv_offset, dev_kv_offset, num_kv_heads, num_splits, attn_scale);
        } else {
            flash_decoding_split_kernel<<<dim3(M, num_heads, num_splits), 32, 0, stream>>>(
                q, k_cache, v_cache, split_scratch, M, kv_offset, dev_kv_offset, num_heads, num_kv_heads, num_splits, attn_scale);
        }
        flash_decoding_merge_kernel<<<dim3(M, num_heads), 32, 0, stream>>>(split_scratch, out, num_heads, num_splits);
    } else {
        dim3 grid((M + 3) / 4, num_heads);
        bf16_flash_attn_kernel<128, true><<<grid, 128, 0, stream>>>(
            q, k_cache, v_cache, out, M, kv_offset, num_heads, num_kv_heads, attn_scale);
    }
    BK_CUDA_CHECK(cudaGetLastError());
}

void launch_causal_gqa_prefill_fp8_mxfp8_out(
    const bf16* q_bf16, const bf16* k_cache, const bf16* v_cache,
    fp8_e4m3* q_fp8_tmp, fp8_e4m3* k_fp8_tmp, fp8_e4m3* v_fp8_tmp,
    float* q_s_tmp, float* k_s_tmp, float* v_s_tmp,
    fp8_e4m3* out_fp8, uint8_t* out_sf,
    int32_t M, int32_t padded_M, int32_t kv_offset, int32_t num_heads, int32_t num_kv_heads,
    int32_t head_dim, float attn_scale, cudaStream_t stream) {
    if (M <= 0) return;
    if (head_dim != 128) throw std::invalid_argument("launch_causal_gqa_prefill_fp8_mxfp8_out expects head_dim == 128");
    const int32_t kv_total = kv_offset + M;
    quantize_heads_bf16_to_fp8_kernel<<<dim3(M, num_heads), 32, 0, stream>>>(q_bf16, q_fp8_tmp, q_s_tmp, num_heads, head_dim);
    quantize_heads_bf16_to_fp8_kernel<<<dim3(kv_total, num_kv_heads), 32, 0, stream>>>(k_cache, k_fp8_tmp, k_s_tmp, num_kv_heads, head_dim);
    quantize_heads_bf16_to_fp8_kernel<<<dim3(kv_total, num_kv_heads), 32, 0, stream>>>(v_cache, v_fp8_tmp, v_s_tmp, num_kv_heads, head_dim);

    dim3 grid((M + 63) / 64, num_heads, 1);
    fp8_flash_attn_mxfp8_out_kernel<128, true, 64><<<grid, 128, 0, stream>>>(
        q_fp8_tmp, k_fp8_tmp, v_fp8_tmp, q_s_tmp, k_s_tmp, v_s_tmp,
        out_fp8, out_sf, M, kv_total, kv_offset, num_heads, num_kv_heads, attn_scale);
    BK_CUDA_CHECK(cudaGetLastError());
    if (padded_M > M) {
        launch_mxfp8_zero_pad_rows(out_fp8, out_sf, M, padded_M, num_heads * head_dim, stream);
    }
}

} // namespace blackwell
