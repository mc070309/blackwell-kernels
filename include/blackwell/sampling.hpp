#pragma once

#include "blackwell/common.hpp"
#include <cstdint>

namespace blackwell {

// Token embedding lookup: out[i] = emb_table[token_ids[i]]
void launch_embed_lookup(
    const bf16*    emb_table,
    const int32_t* token_ids,
    bf16*          out,
    int32_t        num_tokens,
    int32_t        dim,
    cudaStream_t   stream);

// Fast GPU argmax over FP32 logits [rows, vocab_size] -> int32_t out_ids[rows]
void launch_argmax_f32(
    const float* logits,
    int32_t*     out_ids,
    int32_t      rows,
    int32_t      vocab_size,
    cudaStream_t stream);

} // namespace blackwell
