#pragma once

#include "blackwell/common.hpp"
#include <cstddef>
#include <cstdint>

namespace blackwell {

constexpr size_t nvfp4_data_bytes(int32_t rows, int32_t cols) noexcept {
    return static_cast<size_t>(rows) * static_cast<size_t>(cols / 2);
}

constexpr size_t nvfp4_sf_bytes(int32_t rows, int32_t cols) noexcept {
    const size_t r_tiles = (static_cast<size_t>(rows) + 127) / 128;
    const size_t k_tiles = (static_cast<size_t>(cols / 16) + 3) / 4;
    return r_tiles * k_tiles * 512;
}

__host__ __device__ __forceinline__ size_t nvfp4_sf_offset(
    int32_t r, int32_t kb, int32_t k_tiles) noexcept {
    const size_t rt = static_cast<size_t>(r >> 7);
    const size_t kt = static_cast<size_t>(kb >> 2);
    const size_t r0 = static_cast<size_t>(r & 31);
    const size_t r1 = static_cast<size_t>((r >> 5) & 3);
    const size_t k0 = static_cast<size_t>(kb & 3);
    return (rt * static_cast<size_t>(k_tiles) + kt) * 512 + r0 * 16 + r1 * 4 + k0;
}

#ifdef __CUDACC__
__device__ __forceinline__ float nvfp4_ue4m3_to_float(uint8_t bits) noexcept {
    __nv_fp8_e4m3 v;
    v.__x = bits;
    return static_cast<float>(v);
}

__device__ __forceinline__ uint8_t nvfp4_float_to_ue4m3(float x) noexcept {
    if (x <= 0.0f) return 0u;
    if (x > 448.0f) x = 448.0f;
    __nv_fp8_e4m3 v(x);
    return v.__x & 0x7Fu;
}

__device__ __forceinline__ uint8_t pack_f2_e2m1_u8(float a, float b) noexcept {
    return __nv_cvt_float2_to_fp4x2(make_float2(a, b), __NV_E2M1, cudaRoundNearest);
}

__device__ __forceinline__ float2 unpack_e2m1x2_f2(uint8_t packed) noexcept {
    const __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2(packed, __NV_E2M1);
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}
#endif

// Compute global tensor amax on GPU -> d_global_scale = max(amax / (6.0 * 448.0), 1e-6)
void launch_compute_nvfp4_global_scale_bf16(
    const bf16*  in,
    int64_t      numel,
    float*       d_global_scale,
    cudaStream_t stream);

void launch_compute_nvfp4_global_scale_f32(
    const float* in,
    int64_t      numel,
    float*       d_global_scale,
    cudaStream_t stream);

// Quantize BF16 [rows, cols] -> NVFP4 [padded_rows, cols/2] + swizzled VEC16_UE4M3 scales.
void launch_quantize_bf16_to_nvfp4(
    const bf16*  in,
    uint8_t*     out_fp4,
    uint8_t*     out_sf,
    const float* d_global_scale,
    float        host_global_scale,
    int32_t      rows,
    int32_t      padded_rows,
    int32_t      cols,
    cudaStream_t stream);

// Static weight quantizers (return host FP32 global_scale)
float quantize_weight_bf16_to_nvfp4(
    const bf16*  w_bf16,
    uint8_t*     w_fp4,
    uint8_t*     w_sf,
    int32_t      N,
    int32_t      K,
    float*       d_scratch_scale,
    cudaStream_t stream);

float quantize_weight_f32_to_nvfp4(
    const float* w_f32,
    uint8_t*     w_fp4,
    uint8_t*     w_sf,
    int32_t      N,
    int32_t      K,
    float*       d_scratch_scale,
    cudaStream_t stream);

} // namespace blackwell
