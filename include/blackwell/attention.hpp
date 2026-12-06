#pragma once

#include "blackwell/common.hpp"
#include <cstdint>

namespace blackwell {

// Bidirectional Full FlashAttention (d=64): PTX mma.sync.aligned.m16n8k16.bf16 Tensor Core kernel.
void launch_bidir_flash_attn_bf16(
    const bf16*  q,
    const bf16*  k,
    const bf16*  v,
    bf16*        out,
    int32_t      num_tokens,
    int32_t      num_heads,
    int32_t      head_dim,
    float        attn_scale,
    cudaStream_t stream);

// Bidirectional Full FlashAttention (d=64): Blackwell PTX mma.sync.aligned.m16n8k32.e4m3 FP8
// with pre-transposed MMA-packed s_vt (32-bit ld.shared.u32) -> Direct MXFP8 output!
void launch_bidir_flash_attn_fp8_mxfp8_out(
    const fp8_e4m3* q,
    const fp8_e4m3* k,
    const fp8_e4m3* v,
    const float*    q_scale,
    const float*    k_scale,
    const float*    v_scale,
    fp8_e4m3*       out_fp8,
    uint8_t*        out_sf,
    int32_t         num_tokens,
    int32_t         padded_tokens,
    int32_t         num_heads,
    int32_t         head_dim,
    float           attn_scale,
    cudaStream_t    stream);

// Rectangular & Batched FlashAttention (d=64, e.g. Cross-Frame Ring FIFO KV Cache):
// Q: [B, q_len, H, 64], K/V: [B, kv_len, H, 64] -> Direct MXFP8 [padded_M, H*64] output!
void launch_rect_flash_attn_d64_fp8_mxfp8_out(
    const fp8_e4m3* q,
    const fp8_e4m3* k,
    const fp8_e4m3* v,
    const float*    q_scale,
    const float*    k_scale,
    const float*    v_scale,
    fp8_e4m3*       out_fp8,
    uint8_t*        out_sf,
    int32_t         B,
    int32_t         q_len,
    int32_t         kv_len,
    int32_t         padded_M,
    int32_t         num_heads,
    float           attn_scale,
    cudaStream_t    stream);

// Causal GQA Attention (d=128): auto-routes M<=8 to Register-Only Zero-SMEM Split-KV FlashDecoding
// (32 splits, 8x KV reuse at M=4 for GQA 2:1!), and M>8 to BF16 causal online-softmax attention.
// split_scratch must hold at least M * num_heads * 32 * (128 + 2) floats when M <= 8.
// Pass dev_kv_offset != nullptr for Zero-Recapture CUDA Graph capture (reads kv_offset on device!).
void launch_causal_gqa_bf16(
    const bf16*    q,
    const bf16*    k_cache,
    const bf16*    v_cache,
    bf16*          out,
    float*         split_scratch,
    int32_t        M,
    int32_t        kv_offset,
    int32_t        num_heads,
    int32_t        num_kv_heads,
    int32_t        head_dim,
    float          attn_scale,
    cudaStream_t   stream,
    const int32_t* dev_kv_offset = nullptr);

// Causal GQA Prefill FlashAttention (d=128): Blackwell PTX mma.sync.aligned.m16n8k32.e4m3 FP8 -> Direct MXFP8 output!
void launch_causal_gqa_prefill_fp8_mxfp8_out(
    const bf16*  q_bf16,
    const bf16*  k_cache,
    const bf16*  v_cache,
    fp8_e4m3*    q_fp8_tmp,
    fp8_e4m3*    k_fp8_tmp,
    fp8_e4m3*    v_fp8_tmp,
    float*       q_s_tmp,
    float*       k_s_tmp,
    float*       v_s_tmp,
    fp8_e4m3*    out_fp8,
    uint8_t*     out_sf,
    int32_t      M,
    int32_t      padded_M,
    int32_t      kv_offset,
    int32_t      num_heads,
    int32_t      num_kv_heads,
    int32_t      head_dim,
    float        attn_scale,
    cudaStream_t stream);

} // namespace blackwell
