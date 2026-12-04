#include "blackwell/norm.hpp"
#include "blackwell/mxfp8.hpp"

#include <cmath>
#include <stdexcept>

namespace blackwell {

namespace {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float group8_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    return v;
}

template <int kThreads>
__device__ __forceinline__ float block_reduce_sum(float v) {
    constexpr int kWarps = kThreads / 32;
    __shared__ float smem[kWarps];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    v = (threadIdx.x < kWarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) v = warp_sum(v);
    if (threadIdx.x == 0) smem[0] = v;
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ uint2 pack_f4_bf16_u2(float a, float b, float c, float d) {
    __nv_bfloat162 p0 = __floats2bfloat162_rn(a, b);
    __nv_bfloat162 p1 = __floats2bfloat162_rn(c, d);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&p0);
    u.y = *reinterpret_cast<const uint32_t*>(&p1);
    return u;
}

__device__ __forceinline__ uint32_t pack_f4_e4m3_u32(float a, float b, float c, float d) {
    __nv_fp8x2_e4m3 p0(make_float2(a, b));
    __nv_fp8x2_e4m3 p1(make_float2(c, d));
    return static_cast<uint32_t>(p0.__x) | (static_cast<uint32_t>(p1.__x) << 16);
}

// -----------------------------------------------------------------------------
// RMSNorm (BF16)
// -----------------------------------------------------------------------------
template <int kThreads>
__global__ void rms_norm_bf16_kernel(
    const bf16* __restrict__ x,
    const bf16* __restrict__ w,
    bf16*       __restrict__ out,
    int32_t                  dim,
    float                    eps) {
    const int row = blockIdx.x;
    const bf16* xr = x + static_cast<int64_t>(row) * dim;
    bf16*       or_ = out + static_cast<int64_t>(row) * dim;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < dim; d += kThreads) {
        float v = __bfloat162float(xr[d]);
        sq += v * v;
    }
    const float rsqrt = rsqrtf(block_reduce_sum<kThreads>(sq) / static_cast<float>(dim) + eps);
    for (int d = threadIdx.x; d < dim; d += kThreads) {
        float v = __bfloat162float(xr[d]) * rsqrt;
        if (w != nullptr) v *= __bfloat162float(w[d]);
        or_[d] = __float2bfloat16_rn(v);
    }
}

// Fast single-pass register-only RMSNorm -> MXFP8 for dim == kThreads * 4 (1024, 1536, 2048)
template <int kThreads>
__global__ void rms_norm_mxfp8_vec4_kernel(
    const bf16* __restrict__ x,
    const bf16* __restrict__ w,
    fp8_e4m3*   __restrict__ out_fp8,
    uint8_t*    __restrict__ out_sf,
    int32_t                  rows,
    int32_t                  dim,
    int32_t                  k_tiles,
    float                    eps) {

    const int row = blockIdx.x;
    const int col = threadIdx.x * 4;
    const int kb  = threadIdx.x >> 3;
    const int t8  = threadIdx.x & 7;
    const int64_t off = static_cast<int64_t>(row) * dim + col;

    if (row >= rows) {
        *reinterpret_cast<uint32_t*>(out_fp8 + off) = 0u;
        if (t8 == 0) out_sf[mxfp8_sf_offset(row, kb, k_tiles)] = 127u;
        return;
    }

    const uint2 raw = *reinterpret_cast<const uint2*>(x + off);
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float2 v01 = __bfloat1622float2(p[0]), v23 = __bfloat1622float2(p[1]);

    const float sq = (v01.x * v01.x + v01.y * v01.y) + (v23.x * v23.x + v23.y * v23.y);
    const float rsqrt = rsqrtf(block_reduce_sum<kThreads>(sq) / static_cast<float>(dim) + eps);

    float u0 = v01.x * rsqrt, u1 = v01.y * rsqrt, u2 = v23.x * rsqrt, u3 = v23.y * rsqrt;
    if (w != nullptr) {
        const uint2 rw = *reinterpret_cast<const uint2*>(w + col);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&rw);
        float2 w01 = __bfloat1622float2(wp[0]), w23 = __bfloat1622float2(wp[1]);
        u0 *= w01.x; u1 *= w01.y; u2 *= w23.x; u3 *= w23.y;
    }

    const float amax = group8_max(fmaxf(fmaxf(fabsf(u0), fabsf(u1)), fmaxf(fabsf(u2), fabsf(u3))));
    const uint8_t e  = mxfp8_amax_to_ue8m0(amax);
    const float inv  = mxfp8_ue8m0_to_inv_scale(e);
    *reinterpret_cast<uint32_t*>(out_fp8 + off) = pack_f4_e4m3_u32(u0 * inv, u1 * inv, u2 * inv, u3 * inv);
    if (t8 == 0) out_sf[mxfp8_sf_offset(row, kb, k_tiles)] = e;
}

// General RMSNorm -> MXFP8 for ANY dim divisible by 32 (256 threads = 32 blocks of 32 = 1024 elems/sweep)
__global__ void rms_norm_mxfp8_general_kernel(
    const bf16* __restrict__ x,
    const bf16* __restrict__ w,
    fp8_e4m3*   __restrict__ out_fp8,
    uint8_t*    __restrict__ out_sf,
    int32_t                  rows,
    int32_t                  dim,
    int32_t                  k_tiles,
    float                    eps) {

    const int row = blockIdx.x;
    const int t8  = threadIdx.x & 7;
    const int64_t row_base = static_cast<int64_t>(row) * dim;

    if (row >= rows) {
        for (int col = threadIdx.x * 4; col < dim; col += 1024) {
            *reinterpret_cast<uint32_t*>(out_fp8 + row_base + col) = 0u;
            if (t8 == 0) out_sf[mxfp8_sf_offset(row, col >> 5, k_tiles)] = 127u;
        }
        return;
    }

    float sq = 0.0f;
    for (int col = threadIdx.x * 4; col < dim; col += 1024) {
        const uint2 raw = *reinterpret_cast<const uint2*>(x + row_base + col);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float2 v01 = __bfloat1622float2(p[0]), v23 = __bfloat1622float2(p[1]);
        sq += (v01.x * v01.x + v01.y * v01.y) + (v23.x * v23.x + v23.y * v23.y);
    }
    const float rsqrt = rsqrtf(block_reduce_sum<256>(sq) / static_cast<float>(dim) + eps);

    for (int col = threadIdx.x * 4; col < dim; col += 1024) {
        const uint2 raw = *reinterpret_cast<const uint2*>(x + row_base + col);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float2 v01 = __bfloat1622float2(p[0]), v23 = __bfloat1622float2(p[1]);
        float u0 = v01.x * rsqrt, u1 = v01.y * rsqrt, u2 = v23.x * rsqrt, u3 = v23.y * rsqrt;
        if (w != nullptr) {
            const uint2 rw = *reinterpret_cast<const uint2*>(w + col);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&rw);
            float2 w01 = __bfloat1622float2(wp[0]), w23 = __bfloat1622float2(wp[1]);
            u0 *= w01.x; u1 *= w01.y; u2 *= w23.x; u3 *= w23.y;
        }
        const float amax = group8_max(fmaxf(fmaxf(fabsf(u0), fabsf(u1)), fmaxf(fabsf(u2), fabsf(u3))));
        const uint8_t e  = mxfp8_amax_to_ue8m0(amax);
        const float inv  = mxfp8_ue8m0_to_inv_scale(e);
        *reinterpret_cast<uint32_t*>(out_fp8 + row_base + col) =
            pack_f4_e4m3_u32(u0 * inv, u1 * inv, u2 * inv, u3 * inv);
        if (t8 == 0) out_sf[mxfp8_sf_offset(row, col >> 5, k_tiles)] = e;
    }
}

// -----------------------------------------------------------------------------
// Fused PostNorm + Residual + Next PreNorm (BF16 & Zero-Quant MXFP8)
// -----------------------------------------------------------------------------
template <int kThreads>
__global__ void postnorm_res_prenorm_bf16_vec4_kernel(
    const bf16* __restrict__ sub_out,
    const bf16* __restrict__ w_post,
    bf16*       __restrict__ residual,
    const bf16* __restrict__ w_next_pre,
    bf16*       __restrict__ next_out,
    int32_t                  dim,
    float                    eps) {

    const int row = blockIdx.x;
    const int col = threadIdx.x * 4;
    const int64_t off = static_cast<int64_t>(row) * dim + col;

    const uint2 raw_s = *reinterpret_cast<const uint2*>(sub_out + off);
    const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&raw_s);
    float2 s01 = __bfloat1622float2(sp[0]), s23 = __bfloat1622float2(sp[1]);

    if (w_post != nullptr) {
        const float sq = (s01.x * s01.x + s01.y * s01.y) + (s23.x * s23.x + s23.y * s23.y);
        const float rsqrt = rsqrtf(block_reduce_sum<kThreads>(sq) / static_cast<float>(dim) + eps);
        const uint2 rw = *reinterpret_cast<const uint2*>(w_post + col);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&rw);
        float2 w01 = __bfloat1622float2(wp[0]), w23 = __bfloat1622float2(wp[1]);
        s01.x *= rsqrt * w01.x; s01.y *= rsqrt * w01.y;
        s23.x *= rsqrt * w23.x; s23.y *= rsqrt * w23.y;
    }

    const uint2 raw_r = *reinterpret_cast<const uint2*>(residual + off);
    const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&raw_r);
    float2 r01 = __bfloat1622float2(rp[0]), r23 = __bfloat1622float2(rp[1]);

    float u0 = r01.x + s01.x, u1 = r01.y + s01.y, u2 = r23.x + s23.x, u3 = r23.y + s23.y;
    *reinterpret_cast<uint2*>(residual + off) = pack_f4_bf16_u2(u0, u1, u2, u3);

    if (next_out == nullptr) return;

    if (w_next_pre != nullptr) {
        const float sq = (u0 * u0 + u1 * u1) + (u2 * u2 + u3 * u3);
        const float rsqrt = rsqrtf(block_reduce_sum<kThreads>(sq) / static_cast<float>(dim) + eps);
        const uint2 rw = *reinterpret_cast<const uint2*>(w_next_pre + col);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&rw);
        float2 w01 = __bfloat1622float2(wp[0]), w23 = __bfloat1622float2(wp[1]);
        u0 *= rsqrt * w01.x; u1 *= rsqrt * w01.y;
        u2 *= rsqrt * w23.x; u3 *= rsqrt * w23.y;
    }
    *reinterpret_cast<uint2*>(next_out + off) = pack_f4_bf16_u2(u0, u1, u2, u3);
}

__global__ void postnorm_res_prenorm_bf16_general_kernel(
    const bf16* __restrict__ sub_out,
    const bf16* __restrict__ w_post,
    bf16*       __restrict__ residual,
    const bf16* __restrict__ w_next_pre,
    bf16*       __restrict__ next_out,
    int32_t                  dim,
    float                    eps) {

    const int row = blockIdx.x;
    const int64_t rb = static_cast<int64_t>(row) * dim;

    float rsqrt_post = 1.0f;
    if (w_post != nullptr) {
        float sq = 0.0f;
        for (int col = threadIdx.x * 4; col < dim; col += 1024) {
            const uint2 raw = *reinterpret_cast<const uint2*>(sub_out + rb + col);
            const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&raw);
            float2 s01 = __bfloat1622float2(sp[0]), s23 = __bfloat1622float2(sp[1]);
            sq += (s01.x * s01.x + s01.y * s01.y) + (s23.x * s23.x + s23.y * s23.y);
        }
        rsqrt_post = rsqrtf(block_reduce_sum<256>(sq) / static_cast<float>(dim) + eps);
    }

    float sq_res = 0.0f;
    for (int col = threadIdx.x * 4; col < dim; col += 1024) {
        const uint2 raw_s = *reinterpret_cast<const uint2*>(sub_out + rb + col);
        const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&raw_s);
        float2 s01 = __bfloat1622float2(sp[0]), s23 = __bfloat1622float2(sp[1]);
        if (w_post != nullptr) {
            const uint2 rw = *reinterpret_cast<const uint2*>(w_post + col);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&rw);
            float2 w01 = __bfloat1622float2(wp[0]), w23 = __bfloat1622float2(wp[1]);
            s01.x *= rsqrt_post * w01.x; s01.y *= rsqrt_post * w01.y;
            s23.x *= rsqrt_post * w23.x; s23.y *= rsqrt_post * w23.y;
        }
        const uint2 raw_r = *reinterpret_cast<const uint2*>(residual + rb + col);
        const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&raw_r);
        float2 r01 = __bfloat1622float2(rp[0]), r23 = __bfloat1622float2(rp[1]);
        float u0 = r01.x + s01.x, u1 = r01.y + s01.y, u2 = r23.x + s23.x, u3 = r23.y + s23.y;
        *reinterpret_cast<uint2*>(residual + rb + col) = pack_f4_bf16_u2(u0, u1, u2, u3);
        sq_res += (u0 * u0 + u1 * u1) + (u2 * u2 + u3 * u3);
    }

    if (next_out == nullptr) return;
    float rsqrt_next = (w_next_pre != nullptr)
        ? rsqrtf(block_reduce_sum<256>(sq_res) / static_cast<float>(dim) + eps)
        : 1.0f;

    for (int col = threadIdx.x * 4; col < dim; col += 1024) {
        const uint2 raw_r = *reinterpret_cast<const uint2*>(residual + rb + col);
        const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&raw_r);
        float2 r01 = __bfloat1622float2(rp[0]), r23 = __bfloat1622float2(rp[1]);
        float u0 = r01.x, u1 = r01.y, u2 = r23.x, u3 = r23.y;
        if (w_next_pre != nullptr) {
            const uint2 rw = *reinterpret_cast<const uint2*>(w_next_pre + col);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&rw);
            float2 w01 = __bfloat1622float2(wp[0]), w23 = __bfloat1622float2(wp[1]);
            u0 *= rsqrt_next * w01.x; u1 *= rsqrt_next * w01.y;
            u2 *= rsqrt_next * w23.x; u3 *= rsqrt_next * w23.y;
        }
        *reinterpret_cast<uint2*>(next_out + rb + col) = pack_f4_bf16_u2(u0, u1, u2, u3);
    }
}

template <int kThreads>
__global__ void postnorm_res_prenorm_mxfp8_vec4_kernel(
    const bf16* __restrict__ sub_out,
    const bf16* __restrict__ w_post,
    bf16*       __restrict__ residual,
    const bf16* __restrict__ w_next_pre,
    fp8_e4m3*   __restrict__ next_fp8,
    uint8_t*    __restrict__ next_sf,
    int32_t                  rows,
    int32_t                  dim,
    int32_t                  k_tiles,
    float                    eps) {

    const int row = blockIdx.x;
    const int col = threadIdx.x * 4;
    const int kb  = threadIdx.x >> 3;
    const int t8  = threadIdx.x & 7;
    const int64_t off = static_cast<int64_t>(row) * dim + col;

    if (row >= rows) {
        if (next_fp8 != nullptr) {
            *reinterpret_cast<uint32_t*>(next_fp8 + off) = 0u;
            if (t8 == 0) next_sf[mxfp8_sf_offset(row, kb, k_tiles)] = 127u;
        }
        return;
    }

    const uint2 raw_s = *reinterpret_cast<const uint2*>(sub_out + off);
    const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&raw_s);
    float2 s01 = __bfloat1622float2(sp[0]), s23 = __bfloat1622float2(sp[1]);

    if (w_post != nullptr) {
        const float sq = (s01.x * s01.x + s01.y * s01.y) + (s23.x * s23.x + s23.y * s23.y);
        const float rsqrt = rsqrtf(block_reduce_sum<kThreads>(sq) / static_cast<float>(dim) + eps);
        const uint2 rw = *reinterpret_cast<const uint2*>(w_post + col);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&rw);
        float2 w01 = __bfloat1622float2(wp[0]), w23 = __bfloat1622float2(wp[1]);
        s01.x *= rsqrt * w01.x; s01.y *= rsqrt * w01.y;
        s23.x *= rsqrt * w23.x; s23.y *= rsqrt * w23.y;
    }

    const uint2 raw_r = *reinterpret_cast<const uint2*>(residual + off);
    const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&raw_r);
    float2 r01 = __bfloat1622float2(rp[0]), r23 = __bfloat1622float2(rp[1]);

    float u0 = r01.x + s01.x, u1 = r01.y + s01.y, u2 = r23.x + s23.x, u3 = r23.y + s23.y;
    *reinterpret_cast<uint2*>(residual + off) = pack_f4_bf16_u2(u0, u1, u2, u3);

    if (next_fp8 == nullptr) return;

    if (w_next_pre != nullptr) {
        const float sq = (u0 * u0 + u1 * u1) + (u2 * u2 + u3 * u3);
        const float rsqrt = rsqrtf(block_reduce_sum<kThreads>(sq) / static_cast<float>(dim) + eps);
        const uint2 rw = *reinterpret_cast<const uint2*>(w_next_pre + col);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&rw);
        float2 w01 = __bfloat1622float2(wp[0]), w23 = __bfloat1622float2(wp[1]);
        u0 *= rsqrt * w01.x; u1 *= rsqrt * w01.y;
        u2 *= rsqrt * w23.x; u3 *= rsqrt * w23.y;
    }

    const float amax = group8_max(fmaxf(fmaxf(fabsf(u0), fabsf(u1)), fmaxf(fabsf(u2), fabsf(u3))));
    const uint8_t e  = mxfp8_amax_to_ue8m0(amax);
    const float inv  = mxfp8_ue8m0_to_inv_scale(e);
    *reinterpret_cast<uint32_t*>(next_fp8 + off) = pack_f4_e4m3_u32(u0 * inv, u1 * inv, u2 * inv, u3 * inv);
    if (t8 == 0) next_sf[mxfp8_sf_offset(row, kb, k_tiles)] = e;
}

__global__ void postnorm_res_prenorm_mxfp8_general_kernel(
    const bf16* __restrict__ sub_out,
    const bf16* __restrict__ w_post,
    bf16*       __restrict__ residual,
    const bf16* __restrict__ w_next_pre,
    fp8_e4m3*   __restrict__ next_fp8,
    uint8_t*    __restrict__ next_sf,
    int32_t                  rows,
    int32_t                  dim,
    int32_t                  k_tiles,
    float                    eps) {

    const int row = blockIdx.x;
    const int t8  = threadIdx.x & 7;
    const int64_t rb = static_cast<int64_t>(row) * dim;

    if (row >= rows) {
        if (next_fp8 != nullptr) {
            for (int col = threadIdx.x * 4; col < dim; col += 1024) {
                *reinterpret_cast<uint32_t*>(next_fp8 + rb + col) = 0u;
                if (t8 == 0) next_sf[mxfp8_sf_offset(row, col >> 5, k_tiles)] = 127u;
            }
        }
        return;
    }

    float rsqrt_post = 1.0f;
    if (w_post != nullptr) {
        float sq = 0.0f;
        for (int col = threadIdx.x * 4; col < dim; col += 1024) {
            const uint2 raw = *reinterpret_cast<const uint2*>(sub_out + rb + col);
            const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&raw);
            float2 s01 = __bfloat1622float2(sp[0]), s23 = __bfloat1622float2(sp[1]);
            sq += (s01.x * s01.x + s01.y * s01.y) + (s23.x * s23.x + s23.y * s23.y);
        }
        rsqrt_post = rsqrtf(block_reduce_sum<256>(sq) / static_cast<float>(dim) + eps);
    }

    float sq_res = 0.0f;
    for (int col = threadIdx.x * 4; col < dim; col += 1024) {
        const uint2 raw_s = *reinterpret_cast<const uint2*>(sub_out + rb + col);
        const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&raw_s);
        float2 s01 = __bfloat1622float2(sp[0]), s23 = __bfloat1622float2(sp[1]);
        if (w_post != nullptr) {
            const uint2 rw = *reinterpret_cast<const uint2*>(w_post + col);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&rw);
            float2 w01 = __bfloat1622float2(wp[0]), w23 = __bfloat1622float2(wp[1]);
            s01.x *= rsqrt_post * w01.x; s01.y *= rsqrt_post * w01.y;
            s23.x *= rsqrt_post * w23.x; s23.y *= rsqrt_post * w23.y;
        }
        const uint2 raw_r = *reinterpret_cast<const uint2*>(residual + rb + col);
        const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&raw_r);
        float2 r01 = __bfloat1622float2(rp[0]), r23 = __bfloat1622float2(rp[1]);
        float u0 = r01.x + s01.x, u1 = r01.y + s01.y, u2 = r23.x + s23.x, u3 = r23.y + s23.y;
        *reinterpret_cast<uint2*>(residual + rb + col) = pack_f4_bf16_u2(u0, u1, u2, u3);
        sq_res += (u0 * u0 + u1 * u1) + (u2 * u2 + u3 * u3);
    }

    if (next_fp8 == nullptr) return;
    float rsqrt_next = (w_next_pre != nullptr)
        ? rsqrtf(block_reduce_sum<256>(sq_res) / static_cast<float>(dim) + eps)
        : 1.0f;

    for (int col = threadIdx.x * 4; col < dim; col += 1024) {
        const uint2 raw_r = *reinterpret_cast<const uint2*>(residual + rb + col);
        const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&raw_r);
        float2 r01 = __bfloat1622float2(rp[0]), r23 = __bfloat1622float2(rp[1]);
        float u0 = r01.x, u1 = r01.y, u2 = r23.x, u3 = r23.y;
        if (w_next_pre != nullptr) {
            const uint2 rw = *reinterpret_cast<const uint2*>(w_next_pre + col);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&rw);
            float2 w01 = __bfloat1622float2(wp[0]), w23 = __bfloat1622float2(wp[1]);
            u0 *= rsqrt_next * w01.x; u1 *= rsqrt_next * w01.y;
            u2 *= rsqrt_next * w23.x; u3 *= rsqrt_next * w23.y;
        }
        const float amax = group8_max(fmaxf(fmaxf(fabsf(u0), fabsf(u1)), fmaxf(fabsf(u2), fabsf(u3))));
        const uint8_t e  = mxfp8_amax_to_ue8m0(amax);
        const float inv  = mxfp8_ue8m0_to_inv_scale(e);
        *reinterpret_cast<uint32_t*>(next_fp8 + rb + col) =
            pack_f4_e4m3_u32(u0 * inv, u1 * inv, u2 * inv, u3 * inv);
        if (t8 == 0) next_sf[mxfp8_sf_offset(row, col >> 5, k_tiles)] = e;
    }
}

// -----------------------------------------------------------------------------
// LayerNorm + exact GELU_erf
// -----------------------------------------------------------------------------
template <int kThreads>
__global__ void layernorm_gelu_erf_kernel(
    const bf16* __restrict__ x,
    const bf16* __restrict__ w,
    const bf16* __restrict__ b,
    bf16*       __restrict__ out,
    int32_t                  dim,
    float                    eps) {

    const int row = blockIdx.x;
    const bf16* xr  = x + static_cast<int64_t>(row) * dim;
    bf16*       or_ = out + static_cast<int64_t>(row) * dim;

    float sum = 0.0f;
    for (int d = threadIdx.x; d < dim; d += kThreads) sum += __bfloat162float(xr[d]);
    const float mean = block_reduce_sum<kThreads>(sum) / static_cast<float>(dim);

    float var_sum = 0.0f;
    for (int d = threadIdx.x; d < dim; d += kThreads) {
        float diff = __bfloat162float(xr[d]) - mean;
        var_sum += diff * diff;
    }
    const float rsqrt = rsqrtf(block_reduce_sum<kThreads>(var_sum) / static_cast<float>(dim) + eps);
    constexpr float kInvSqrt2 = 0.7071067811865475f;

    for (int d = threadIdx.x; d < dim; d += kThreads) {
        float v = (__bfloat162float(xr[d]) - mean) * rsqrt;
        if (w != nullptr) v *= __bfloat162float(w[d]);
        if (b != nullptr) v += __bfloat162float(b[d]);
        const float g = 0.5f * v * (1.0f + erff(v * kInvSqrt2));
        or_[d] = __float2bfloat16_rn(g);
    }
}

// -----------------------------------------------------------------------------
// MTP Concat + Dual RMSNorm (any dim)
// -----------------------------------------------------------------------------
__global__ void mtp_concat_norm_kernel(
    const bf16* __restrict__ e_emb,
    const bf16* __restrict__ h_hidden,
    const bf16* __restrict__ enorm_w,
    const bf16* __restrict__ hnorm_w,
    bf16*       __restrict__ out_2d,
    int32_t                  dim,
    float                    eps) {

    const int row = blockIdx.x;
    const bf16* er = e_emb + static_cast<int64_t>(row) * dim;
    const bf16* hr = h_hidden + static_cast<int64_t>(row) * dim;
    bf16* dst = out_2d + static_cast<int64_t>(row) * (2LL * dim);

    float sq_e = 0.0f, sq_h = 0.0f;
    for (int d = threadIdx.x; d < dim; d += 256) {
        float ve = __bfloat162float(er[d]);
        float vh = __bfloat162float(hr[d]);
        sq_e += ve * ve;
        sq_h += vh * vh;
    }
    const float rs_e = rsqrtf(block_reduce_sum<256>(sq_e) / static_cast<float>(dim) + eps);
    const float rs_h = rsqrtf(block_reduce_sum<256>(sq_h) / static_cast<float>(dim) + eps);

    for (int d = threadIdx.x; d < dim; d += 256) {
        dst[d]       = __float2bfloat16_rn(__bfloat162float(er[d]) * rs_e * __bfloat162float(enorm_w[d]));
        dst[dim + d] = __float2bfloat16_rn(__bfloat162float(hr[d]) * rs_h * __bfloat162float(hnorm_w[d]));
    }
}

} // namespace

void launch_rms_norm(
    const bf16* x, const bf16* w, bf16* out, int32_t rows, int32_t dim, float eps, cudaStream_t stream) {
    if (rows <= 0) return;
    rms_norm_bf16_kernel<256><<<rows, 256, 0, stream>>>(x, w, out, dim, eps);
    BK_CUDA_CHECK(cudaGetLastError());
}

void launch_rms_norm_mxfp8(
    const bf16* x, const bf16* w, fp8_e4m3* out_fp8, uint8_t* out_sf,
    int32_t rows, int32_t padded_rows, int32_t dim, float eps, cudaStream_t stream) {
    if (rows <= 0) return;
    if ((dim % 32) != 0) throw std::invalid_argument("launch_rms_norm_mxfp8 requires dim % 32 == 0");
    const int32_t k_tiles = ((dim / 32) + 3) / 4;
    if (dim == 1024) {
        rms_norm_mxfp8_vec4_kernel<256><<<padded_rows, 256, 0, stream>>>(x, w, out_fp8, out_sf, rows, dim, k_tiles, eps);
    } else if (dim == 1536) {
        rms_norm_mxfp8_vec4_kernel<384><<<padded_rows, 384, 0, stream>>>(x, w, out_fp8, out_sf, rows, dim, k_tiles, eps);
    } else if (dim == 2048) {
        rms_norm_mxfp8_vec4_kernel<512><<<padded_rows, 512, 0, stream>>>(x, w, out_fp8, out_sf, rows, dim, k_tiles, eps);
    } else {
        rms_norm_mxfp8_general_kernel<<<padded_rows, 256, 0, stream>>>(x, w, out_fp8, out_sf, rows, dim, k_tiles, eps);
    }
    BK_CUDA_CHECK(cudaGetLastError());
}

void launch_postnorm_res_prenorm(
    const bf16* sub_out, const bf16* w_post, bf16* residual, const bf16* w_next_pre, bf16* next_out,
    int32_t rows, int32_t dim, float eps, cudaStream_t stream) {
    if (rows <= 0) return;
    if ((dim % 4) != 0) throw std::invalid_argument("launch_postnorm_res_prenorm requires dim % 4 == 0");
    if (dim == 1024) {
        postnorm_res_prenorm_bf16_vec4_kernel<256><<<rows, 256, 0, stream>>>(sub_out, w_post, residual, w_next_pre, next_out, dim, eps);
    } else if (dim == 1536) {
        postnorm_res_prenorm_bf16_vec4_kernel<384><<<rows, 384, 0, stream>>>(sub_out, w_post, residual, w_next_pre, next_out, dim, eps);
    } else if (dim == 2048) {
        postnorm_res_prenorm_bf16_vec4_kernel<512><<<rows, 512, 0, stream>>>(sub_out, w_post, residual, w_next_pre, next_out, dim, eps);
    } else {
        postnorm_res_prenorm_bf16_general_kernel<<<rows, 256, 0, stream>>>(sub_out, w_post, residual, w_next_pre, next_out, dim, eps);
    }
    BK_CUDA_CHECK(cudaGetLastError());
}

void launch_postnorm_res_prenorm_mxfp8(
    const bf16* sub_out, const bf16* w_post, bf16* residual, const bf16* w_next_pre,
    fp8_e4m3* next_fp8, uint8_t* next_sf, int32_t rows, int32_t padded_rows, int32_t dim,
    float eps, cudaStream_t stream) {
    if (rows <= 0) return;
    if ((dim % 32) != 0) throw std::invalid_argument("launch_postnorm_res_prenorm_mxfp8 requires dim % 32 == 0");
    const int32_t k_tiles = ((dim / 32) + 3) / 4;
    const int32_t grid = (next_fp8 != nullptr) ? padded_rows : rows;
    if (dim == 1024) {
        postnorm_res_prenorm_mxfp8_vec4_kernel<256><<<grid, 256, 0, stream>>>(
            sub_out, w_post, residual, w_next_pre, next_fp8, next_sf, rows, dim, k_tiles, eps);
    } else if (dim == 1536) {
        postnorm_res_prenorm_mxfp8_vec4_kernel<384><<<grid, 384, 0, stream>>>(
            sub_out, w_post, residual, w_next_pre, next_fp8, next_sf, rows, dim, k_tiles, eps);
    } else if (dim == 2048) {
        postnorm_res_prenorm_mxfp8_vec4_kernel<512><<<grid, 512, 0, stream>>>(
            sub_out, w_post, residual, w_next_pre, next_fp8, next_sf, rows, dim, k_tiles, eps);
    } else {
        postnorm_res_prenorm_mxfp8_general_kernel<<<grid, 256, 0, stream>>>(
            sub_out, w_post, residual, w_next_pre, next_fp8, next_sf, rows, dim, k_tiles, eps);
    }
    BK_CUDA_CHECK(cudaGetLastError());
}

void launch_layernorm_gelu_erf(
    const bf16* x, const bf16* w, const bf16* b, bf16* out, int32_t rows, int32_t dim, float eps, cudaStream_t stream) {
    if (rows <= 0) return;
    layernorm_gelu_erf_kernel<256><<<rows, 256, 0, stream>>>(x, w, b, out, dim, eps);
    BK_CUDA_CHECK(cudaGetLastError());
}

void launch_mtp_concat_norm(
    const bf16* e_emb, const bf16* h_hidden, const bf16* enorm_w, const bf16* hnorm_w,
    bf16* out_2d, int32_t rows, int32_t dim, float eps, cudaStream_t stream) {
    if (rows <= 0) return;
    mtp_concat_norm_kernel<<<rows, 256, 0, stream>>>(e_emb, h_hidden, enorm_w, hnorm_w, out_2d, dim, eps);
    BK_CUDA_CHECK(cudaGetLastError());
}

} // namespace blackwell
