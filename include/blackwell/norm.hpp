#pragma once

#include "blackwell/common.hpp"
#include <cstdint>

namespace blackwell {

// RMSNorm: out = RMSNorm(x, w, eps) (any dim > 0)
void launch_rms_norm(
    const bf16*  x,
    const bf16*  w,
    bf16*        out,
    int32_t      rows,
    int32_t      dim,
    float        eps,
    cudaStream_t stream);

// Zero-Quantization RMSNorm writing Blackwell MXFP8 (VEC32_UE8M0) directly.
// Supports any dim divisible by 32 (fast single-pass register path for dim in {1024, 1536, 2048}).
void launch_rms_norm_mxfp8(
    const bf16*  x,
    const bf16*  w,
    fp8_e4m3*    out_fp8,
    uint8_t*     out_sf,
    int32_t      rows,
    int32_t      padded_rows,
    int32_t      dim,
    float        eps,
    cudaStream_t stream);

// Fused Post-RMSNorm (optional if w_post == nullptr) + In-Place Residual Add +
// Next Pre-RMSNorm (optional if next_out == nullptr). Supports standard Pre-Norm and Gemma/GLM Sandwich Norm!
// Works for any dim divisible by 4.
void launch_postnorm_res_prenorm(
    const bf16*  sub_out,
    const bf16*  w_post,     // nullable
    bf16*        residual,   // updated in-place
    const bf16*  w_next_pre, // nullable
    bf16*        next_out,   // nullable
    int32_t      rows,
    int32_t      dim,
    float        eps,
    cudaStream_t stream);

// Zero-Quantization MXFP8 version of PostNorm + Residual + PreNorm.
// Supports any dim divisible by 32 (fast single-pass register path for dim in {1024, 1536, 2048}).
void launch_postnorm_res_prenorm_mxfp8(
    const bf16*  sub_out,
    const bf16*  w_post,
    bf16*        residual,
    const bf16*  w_next_pre,
    fp8_e4m3*    next_fp8,
    uint8_t*     next_sf,
    int32_t      rows,
    int32_t      padded_rows,
    int32_t      dim,
    float        eps,
    cudaStream_t stream);

// LayerNorm (mean + var + weight + bias) + exact GELU_erf
void launch_layernorm_gelu_erf(
    const bf16*  x,
    const bf16*  w,
    const bf16*  b,
    bf16*        out,
    int32_t      rows,
    int32_t      dim,
    float        eps,
    cudaStream_t stream);

// MTP (NextN) fusion: out_2d[r, 0:dim] = RMSNorm(e[r], enorm), out_2d[r, dim:2*dim] = RMSNorm(h[r], hnorm)
void launch_mtp_concat_norm(
    const bf16*  e_emb,
    const bf16*  h_hidden,
    const bf16*  enorm_w,
    const bf16*  hnorm_w,
    bf16*        out_2d,
    int32_t      rows,
    int32_t      dim,
    float        eps,
    cudaStream_t stream);

} // namespace blackwell
