#include "blackwell/activation.hpp"
#include "blackwell/mxfp8.hpp"

#include <cmath>

namespace blackwell {

namespace {

__device__ __forceinline__ float group8_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    return v;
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

template <bool kGeluTanh>
__device__ __forceinline__ float gate_act(float x) {
    if constexpr (!kGeluTanh) {
        return x / (1.0f + __expf(-x));
    } else {
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        constexpr float kCoeff       = 0.044715f;
        const float inner = kSqrt2OverPi * (x + kCoeff * x * x * x);
        return 0.5f * x * (1.0f + tanhf(inner));
    }
}

template <bool kGeluTanh>
__global__ void fused_glu_bf16_kernel(
    const bf16* __restrict__ gate_up,
    bf16*       __restrict__ out,
    int32_t                  rows,
    int32_t                  d_ff) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tot = static_cast<int64_t>(rows) * (d_ff / 4);
    if (idx >= tot) return;

    const int32_t r   = static_cast<int32_t>(idx / (d_ff / 4));
    const int32_t col = static_cast<int32_t>((idx % (d_ff / 4)) * 4);
    const bf16* row_p = gate_up + static_cast<int64_t>(r) * (2LL * d_ff);

    const uint2 rg = *reinterpret_cast<const uint2*>(row_p + col);
    const uint2 ru = *reinterpret_cast<const uint2*>(row_p + d_ff + col);
    const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&rg);
    const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&ru);
    float2 g01 = __bfloat1622float2(gp[0]), g23 = __bfloat1622float2(gp[1]);
    float2 u01 = __bfloat1622float2(up[0]), u23 = __bfloat1622float2(up[1]);

    *reinterpret_cast<uint2*>(out + static_cast<int64_t>(r) * d_ff + col) = pack_f4_bf16_u2(
        gate_act<kGeluTanh>(g01.x) * u01.x, gate_act<kGeluTanh>(g01.y) * u01.y,
        gate_act<kGeluTanh>(g23.x) * u23.x, gate_act<kGeluTanh>(g23.y) * u23.y);
}

template <bool kGeluTanh>
__global__ void fused_glu_mxfp8_kernel(
    const bf16* __restrict__ gate_up,
    fp8_e4m3*   __restrict__ out_fp8,
    uint8_t*    __restrict__ out_sf,
    int32_t                  rows,
    int32_t                  padded_rows,
    int32_t                  d_ff,
    int32_t                  k_blks,
    int32_t                  k_tiles) {

    const int32_t g8 = (blockIdx.x * blockDim.x + threadIdx.x) >> 3;
    const int32_t t8 = threadIdx.x & 7;
    if (g8 >= padded_rows * k_blks) return;

    const int32_t r   = g8 / k_blks;
    const int32_t kb  = g8 - r * k_blks;
    const int32_t col = kb * 32 + t8 * 4;
    const int64_t out_off = static_cast<int64_t>(r) * d_ff + col;

    if (r >= rows) {
        *reinterpret_cast<uint32_t*>(out_fp8 + out_off) = 0u;
        if (t8 == 0) out_sf[mxfp8_sf_offset(r, kb, k_tiles)] = 127u;
        return;
    }

    const bf16* row_p = gate_up + static_cast<int64_t>(r) * (2LL * d_ff);
    const uint2 rg = *reinterpret_cast<const uint2*>(row_p + col);
    const uint2 ru = *reinterpret_cast<const uint2*>(row_p + d_ff + col);
    const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&rg);
    const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&ru);
    float2 g01 = __bfloat1622float2(gp[0]), g23 = __bfloat1622float2(gp[1]);
    float2 u01 = __bfloat1622float2(up[0]), u23 = __bfloat1622float2(up[1]);

    const float y0 = gate_act<kGeluTanh>(g01.x) * u01.x;
    const float y1 = gate_act<kGeluTanh>(g01.y) * u01.y;
    const float y2 = gate_act<kGeluTanh>(g23.x) * u23.x;
    const float y3 = gate_act<kGeluTanh>(g23.y) * u23.y;

    const float amax = group8_max(fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
    const uint8_t e  = mxfp8_amax_to_ue8m0(amax);
    const float inv  = mxfp8_ue8m0_to_inv_scale(e);
    *reinterpret_cast<uint32_t*>(out_fp8 + out_off) = pack_f4_e4m3_u32(y0 * inv, y1 * inv, y2 * inv, y3 * inv);
    if (t8 == 0) out_sf[mxfp8_sf_offset(r, kb, k_tiles)] = e;
}

} // namespace

void launch_fused_swiglu(const bf16* gate_up, bf16* out, int32_t rows, int32_t d_ff, cudaStream_t stream) {
    if (rows <= 0) return;
    const int64_t tot = static_cast<int64_t>(rows) * (d_ff / 4);
    fused_glu_bf16_kernel<false><<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(gate_up, out, rows, d_ff);
    BK_CUDA_CHECK(cudaGetLastError());
}

void launch_fused_swiglu_mxfp8(
    const bf16* gate_up, fp8_e4m3* out_fp8, uint8_t* out_sf,
    int32_t rows, int32_t padded_rows, int32_t d_ff, cudaStream_t stream) {
    if (rows <= 0) return;
    const int32_t k_blks  = d_ff / 32;
    const int32_t k_tiles = (k_blks + 3) / 4;
    const int64_t threads = static_cast<int64_t>(padded_rows) * k_blks * 8;
    fused_glu_mxfp8_kernel<false><<<static_cast<int>((threads + 255) / 256), 256, 0, stream>>>(
        gate_up, out_fp8, out_sf, rows, padded_rows, d_ff, k_blks, k_tiles);
    BK_CUDA_CHECK(cudaGetLastError());
}

void launch_fused_geglu(const bf16* gate_up, bf16* out, int32_t rows, int32_t d_ff, cudaStream_t stream) {
    if (rows <= 0) return;
    const int64_t tot = static_cast<int64_t>(rows) * (d_ff / 4);
    fused_glu_bf16_kernel<true><<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(gate_up, out, rows, d_ff);
    BK_CUDA_CHECK(cudaGetLastError());
}

void launch_fused_geglu_mxfp8(
    const bf16* gate_up, fp8_e4m3* out_fp8, uint8_t* out_sf,
    int32_t rows, int32_t padded_rows, int32_t d_ff, cudaStream_t stream) {
    if (rows <= 0) return;
    const int32_t k_blks  = d_ff / 32;
    const int32_t k_tiles = (k_blks + 3) / 4;
    const int64_t threads = static_cast<int64_t>(padded_rows) * k_blks * 8;
    fused_glu_mxfp8_kernel<true><<<static_cast<int>((threads + 255) / 256), 256, 0, stream>>>(
        gate_up, out_fp8, out_sf, rows, padded_rows, d_ff, k_blks, k_tiles);
    BK_CUDA_CHECK(cudaGetLastError());
}

} // namespace blackwell
