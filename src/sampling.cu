#include "blackwell/sampling.hpp"

namespace blackwell {

namespace {

__global__ void embed_lookup_kernel(
    const bf16*    __restrict__ table,
    const int32_t* __restrict__ ids,
    bf16*          __restrict__ out,
    int32_t                     dim) {
    const int tok = blockIdx.x;
    const int32_t id = ids[tok];
    const bf16* src = table + static_cast<int64_t>(id) * dim;
    bf16*       dst = out + static_cast<int64_t>(tok) * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) dst[d] = src[d];
}

__global__ void argmax_f32_kernel(
    const float* __restrict__ logits,
    int32_t*     __restrict__ out_ids,
    int32_t                   vocab_size) {
    const int row = blockIdx.x;
    const float* lr = logits + static_cast<int64_t>(row) * vocab_size;

    float   best_v = -1e38f;
    int32_t best_i = 0;
    for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
        float v = lr[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float   ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }

    __shared__ float   s_v[8];
    __shared__ int32_t s_i[8];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    if (lane == 0) { s_v[wid] = best_v; s_i[wid] = best_i; }
    __syncthreads();

    if (threadIdx.x == 0) {
        float   fv = s_v[0];
        int32_t fi = s_i[0];
        for (int w = 1; w < 8; ++w) {
            if (s_v[w] > fv || (s_v[w] == fv && s_i[w] < fi)) { fv = s_v[w]; fi = s_i[w]; }
        }
        out_ids[row] = fi;
    }
}

} // namespace

void launch_embed_lookup(
    const bf16* emb_table, const int32_t* token_ids, bf16* out,
    int32_t num_tokens, int32_t dim, cudaStream_t stream) {
    if (num_tokens <= 0) return;
    embed_lookup_kernel<<<num_tokens, 256, 0, stream>>>(emb_table, token_ids, out, dim);
    BK_CUDA_CHECK(cudaGetLastError());
}

void launch_argmax_f32(
    const float* logits, int32_t* out_ids, int32_t rows, int32_t vocab_size, cudaStream_t stream) {
    if (rows <= 0) return;
    argmax_f32_kernel<<<rows, 256, 0, stream>>>(logits, out_ids, vocab_size);
    BK_CUDA_CHECK(cudaGetLastError());
}

} // namespace blackwell
