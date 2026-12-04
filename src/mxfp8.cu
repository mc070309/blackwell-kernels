#include "blackwell/mxfp8.hpp"

namespace blackwell {

namespace {

__device__ __forceinline__ float group8_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    return v;
}

__device__ __forceinline__ uint32_t pack_f4_e4m3_u32(float a, float b, float c, float d) {
    __nv_fp8x2_e4m3 p0(make_float2(a, b));
    __nv_fp8x2_e4m3 p1(make_float2(c, d));
    return static_cast<uint32_t>(p0.__x) | (static_cast<uint32_t>(p1.__x) << 16);
}

__global__ void quantize_bf16_to_mxfp8_kernel(
    const bf16* __restrict__ x,
    fp8_e4m3*   __restrict__ out_q,
    uint8_t*    __restrict__ out_sf,
    int32_t                  rows,
    int32_t                  padded_rows,
    int32_t                  cols,
    int32_t                  k_blks,
    int32_t                  k_tiles) {

    const int32_t g8 = (blockIdx.x * blockDim.x + threadIdx.x) >> 3;
    const int32_t t8 = threadIdx.x & 7;
    if (g8 >= padded_rows * k_blks) return;

    const int32_t r   = g8 / k_blks;
    const int32_t kb  = g8 - r * k_blks;
    const int32_t col = kb * 32 + t8 * 4;
    const int64_t off = static_cast<int64_t>(r) * cols + col;

    if (r >= rows) {
        *reinterpret_cast<uint32_t*>(out_q + off) = 0u;
        if (t8 == 0) out_sf[mxfp8_sf_offset(r, kb, k_tiles)] = 127u;
        return;
    }

    const uint2 raw = *reinterpret_cast<const uint2*>(x + off);
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 v01 = __bfloat1622float2(p[0]);
    const float2 v23 = __bfloat1622float2(p[1]);

    const float amax = group8_max(fmaxf(fmaxf(fabsf(v01.x), fabsf(v01.y)), fmaxf(fabsf(v23.x), fabsf(v23.y))));
    const uint8_t e  = mxfp8_amax_to_ue8m0(amax);
    const float inv  = mxfp8_ue8m0_to_inv_scale(e);

    *reinterpret_cast<uint32_t*>(out_q + off) =
        pack_f4_e4m3_u32(v01.x * inv, v01.y * inv, v23.x * inv, v23.y * inv);
    if (t8 == 0) out_sf[mxfp8_sf_offset(r, kb, k_tiles)] = e;
}

__global__ void mxfp8_zero_pad_rows_kernel(
    fp8_e4m3* __restrict__ out_q,
    uint8_t*  __restrict__ out_sf,
    int32_t                rows,
    int32_t                padded_rows,
    int32_t                cols,
    int32_t                k_blks,
    int32_t                k_tiles) {

    const int32_t g8 = (blockIdx.x * blockDim.x + threadIdx.x) >> 3;
    const int32_t t8 = threadIdx.x & 7;
    const int32_t pad_rows = padded_rows - rows;
    if (g8 >= pad_rows * k_blks) return;

    const int32_t r   = rows + (g8 / k_blks);
    const int32_t kb  = g8 % k_blks;
    const int32_t col = kb * 32 + t8 * 4;
    *reinterpret_cast<uint32_t*>(out_q + static_cast<int64_t>(r) * cols + col) = 0u;
    if (t8 == 0) out_sf[mxfp8_sf_offset(r, kb, k_tiles)] = 127u;
}

} // namespace

void launch_quantize_bf16_to_mxfp8(
    const bf16* x, fp8_e4m3* out_q, uint8_t* out_sf,
    int32_t rows, int32_t padded_rows, int32_t cols, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return;
    const int32_t k_blks  = cols / 32;
    const int32_t k_tiles = (k_blks + 3) / 4;
    const int64_t threads = static_cast<int64_t>(padded_rows) * k_blks * 8;
    constexpr int kBlock  = 256;
    const int grid = static_cast<int>((threads + kBlock - 1) / kBlock);
    quantize_bf16_to_mxfp8_kernel<<<grid, kBlock, 0, stream>>>(
        x, out_q, out_sf, rows, padded_rows, cols, k_blks, k_tiles);
    BK_CUDA_CHECK(cudaGetLastError());
}

void quantize_weight_bf16_to_mxfp8(
    const bf16* w_bf16, fp8_e4m3* w_fp8, uint8_t* w_sf,
    int32_t rows, int32_t cols, cudaStream_t stream) {
    const int32_t padded_rows = static_cast<int32_t>(align_up(static_cast<size_t>(rows), 128));
    launch_quantize_bf16_to_mxfp8(w_bf16, w_fp8, w_sf, rows, padded_rows, cols, stream);
}

void launch_mxfp8_zero_pad_rows(
    fp8_e4m3* out_q, uint8_t* out_sf,
    int32_t rows, int32_t padded_rows, int32_t cols, cudaStream_t stream) {
    if (padded_rows <= rows || cols <= 0) return;
    const int32_t k_blks  = cols / 32;
    const int32_t k_tiles = (k_blks + 3) / 4;
    const int64_t threads = static_cast<int64_t>(padded_rows - rows) * k_blks * 8;
    constexpr int kBlock  = 256;
    const int grid = static_cast<int>((threads + kBlock - 1) / kBlock);
    mxfp8_zero_pad_rows_kernel<<<grid, kBlock, 0, stream>>>(
        out_q, out_sf, rows, padded_rows, cols, k_blks, k_tiles);
    BK_CUDA_CHECK(cudaGetLastError());
}

} // namespace blackwell
