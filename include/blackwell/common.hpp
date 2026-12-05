#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace blackwell {

using bf16     = __nv_bfloat16;
using fp8_e4m3 = __nv_fp8_e4m3;

inline void cuda_check(cudaError_t err, const char* expr, const char* file, int line) {
    if (err != cudaSuccess) {
        char buf[512];
        std::snprintf(buf, sizeof(buf), "CUDA error %d (%s) at %s:%d in `%s`",
                      static_cast<int>(err), cudaGetErrorString(err), file, line, expr);
        throw std::runtime_error(buf);
    }
}

#define BK_CUDA_CHECK(expr) ::blackwell::cuda_check((expr), #expr, __FILE__, __LINE__)

constexpr size_t align_up(size_t n, size_t align) noexcept {
    return (n + align - 1) & ~(align - 1);
}

// Blackwell Native OCP Microscaling MXFP8 (VEC32_UE8M0) weight descriptor.
// Every 32 contiguous elements along K share one 8-bit UE8M0 power-of-2 scale factor
// stored in cuBLASLt's 128x4 swizzled block-scaling layout.
struct MxFp8Weight {
    const fp8_e4m3* data = nullptr; // [N, K] row-major FP8 E4M3
    const uint8_t*  sf   = nullptr; // swizzled 128x4 UE8M0 scale factors
};

// Blackwell Native NVIDIA NVFP4 (CUDA_R_4F_E2M1 + VEC16_UE4M3) weight descriptor.
// Every 16 contiguous elements along K share one 8-bit unsigned E4M3 micro-scale factor
// stored in cuBLASLt's 128x4 swizzled block-scaling layout, scaled by a tensor-level FP32 global_scale.
struct NvFp4Weight {
    const uint8_t* data         = nullptr; // [N, K / 2] packed FP4 E2M1x2
    const uint8_t* sf           = nullptr; // swizzled 128x4 UE4M3 micro-scales (16 elem/block)
    float          global_scale = 1.0f;    // tensor-level FP32 dequant scale = amax / (6.0 * 448.0)
};

} // namespace blackwell
