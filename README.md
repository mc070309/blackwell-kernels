# blackwell-kernels

Zero-dependency **C++20 / CUDA 20** operator library targeting **NVIDIA Blackwell (`sm_120`, RTX 50 series)** GPUs.

Extracted and generalized from production inference engines built for Blackwell — [`eg2-cuda`](https://github.com/mc070309/eg2-cuda) (EmbeddingGemma 2) and [`glm-ocr-cuda`](https://github.com/mc070309/glm-ocr-cuda) (GLM-OCR) — so new model backends (Transformers, VLMs, Hybrid Conv/Attention architectures) can drop in battle-tested `sm_120` kernels via CMake `add_subdirectory` or `FetchContent`.

---

## Included Operators

| Module | Header | Highlights |
| :--- | :--- | :--- |
| **Blackwell OCP MXFP8** | `blackwell/mxfp8.hpp` | Native `VEC32_UE8M0` `128×4` swizzle indexing, 4-instruction IEEE-754 UE8M0 exponent quantizer, dynamic/static quantizers, and trailing row zero-pad |
| **GEMM & Decode GEMV** | `blackwell/gemm.hpp` | Heuristic-cached `cuBLASLt` BF16 / MXFP8 GEMM (with `CUBLASLT_EPILOGUE_BIAS` + 2D `uint2` vectorized bias fallback) + **64-bit/128-bit vectorized W8A16 MXFP8 Decode GEMV (`M = 1..8`)** (reuses weights across speculative verify tokens, BF16 & FP32 out) |
| **Zero-Quant Fused Norms** | `blackwell/norm.hpp` | `RMSNorm`, Sandwich/Pre-Norm `PostNorm+Res+PreNorm` writing **MXFP8 directly** (any `dim % 32 == 0`, zero-SMEM register fast paths for `1024 / 1536 / 2048`), `LayerNorm+GELU_erf`, and `MTP ConcatNorm` |
| **Zero-Quant Activations** | `blackwell/activation.hpp` | Fused `SwiGLU` and `GeGLU` (BF16 & direct MXFP8 output) |
| **Tensor Core FlashAttention** | `blackwell/attention.hpp` | Hand-written PTX `mma.sync.aligned.m16n8k16.bf16` (`d=64` Bidir), **`m16n8k32.e4m3` FP8 FlashAttention (`d=64` Bidir & `d=128` Causal GQA) → direct MXFP8 output**, and **Zero-SMEM Register-Only 32-Split GQA FlashDecoding (`d=128`, `M = 1..8`, CUDA-Graph dynamic `dev_kv_offset`)** |
| **2D / 3D RoPE + KV Write** | `blackwell/rope.hpp` | **Zero-SMEM Register-Only** 2D Axial Split-Half RoPE (`d=64`, optional `q_norm`/`k_norm`, BF16 & FP8) and 1D/3D Interleaved M-RoPE + `uint2` KV Cache scatter (CUDA-Graph dynamic `dev_kv_offset`) |
| **Memory & IO Primitives** | `blackwell/arena.hpp`, `safetensors.hpp`, `sampling.hpp` | Zero-fragmentation RAII `GpuArena` bump allocator, zero-dependency C++20 Safetensors reader (BF16/F16/F32), embedding lookup, and **2-stage multi-SM `float4` GPU argmax** (CUDA-Graph safe) |

---

## Microbenchmarks (NVIDIA GeForce RTX 5060 Laptop GPU, Blackwell `sm_120`, 26 SMs, 8 GB GDDR7)

All numbers below are directly measured by `build/bench_kernels` (L2-cold GDDR7 rotation for Decode GEMV):

### 1. Compute-Bound GEMM (`cuBLASLt` BF16 vs Blackwell Native MXFP8 `VEC32_UE8M0`)

| Shape (`M × N × K`) | BF16 | Blackwell MXFP8 | Speedup |
| :--- | :---: | :---: | :---: |
| `1024 × 4096 × 1024` (ViT MLP) | 0.248 ms (`34.6 TF/s`) | **0.077 ms (`112.1 TF/s`)** | **3.24×** |
| `4096 × 8192 × 1024` (ViT Fused GateUp) | 2.073 ms (`33.2 TF/s`) | **0.682 ms (`100.7 TF/s`)** | **3.04×** |
| `1024 × 9216 × 1536` (LLM Prefill MLP) | 0.912 ms (`31.8 TF/s`) | **0.274 ms (`105.7 TF/s`)** | **3.33×** |
| `2048 × 4096 × 4096` (Large 4K Square) | 1.920 ms (`35.8 TF/s`) | **0.586 ms (`117.3 TF/s`)** | **3.28×** |

### 2. Memory-Bound Decode GEMV (L2-Cold GDDR7: BF16 vs Vectorized W8A16 MXFP8)

*(Theoretical ceiling of `1.03125 B/param` MXFP8 vs `2.0 B/param` BF16 is `1.94×`.)*

| Workload (`N × K`, `M`) | BF16 GEMV | W8A16 MXFP8 GEMV | Speedup |
| :--- | :---: | :---: | :---: |
| LLM MLP `9216 × 1536` (`M = 1`) | 0.081 ms (`347.5 GB/s`) | **0.045 ms (`325.1 GB/s`)** | **1.81×** |
| MTP-3 Verify `9216 × 1536` (`M = 4`) | 0.087 ms (`324.9 GB/s`) | **0.047 ms (`311.3 GB/s`)** | **1.86×** |
| LM Head `59392 × 1536` (`M = 1`, FP32 out) | 0.555 ms (`328.5 GB/s`) | **0.287 ms (`327.9 GB/s`)** | **1.94×** |
| LM Head `59392 × 1536` (`M = 4`, FP32 out) | 0.553 ms (`330.1 GB/s`) | **0.304 ms (`309.2 GB/s`)** | **1.82×** |

### 3. PTX Tensor Core FlashAttention & Split-KV FlashDecoding

| Kernel | Config | Throughput / Bandwidth | Speedup |
| :--- | :--- | :---: | :---: |
| `bidir_flash_attn_bf16` (`m16n8k16.bf16`) | `d=64, H=16, N=4096` | 2.610 ms (`26.3 TF/s`) | 1.00× |
| `bidir_flash_attn_fp8_mxfp8_out` (`m16n8k32.e4m3`) | `d=64, H=16, N=4096` (emits MXFP8 directly) | **2.050 ms (`33.5 TF/s`)** | **1.27×** |
| `causal_gqa_bf16` (Reg-Only 32-Split FlashDecoding) | `d=128, 16Q/8KV, KV=4096, M=1` | **0.044 ms (`378.1 GB/s`)** | **1.66×** vs 8-split |
| `causal_gqa_bf16` (Reg-Only 32-Split FlashDecoding) | `d=128, 16Q/8KV, KV=4096, M=4` (MTP-3) | **0.084 ms (`798.0 eff GB/s`)** | **1.15×** vs 8-split |

### 4. Zero-Quantization Fused Norm, Activation, RoPE & Sampling Kernels (`N = 4096`)

| Kernel | Shape | Latency | Effective Bandwidth |
| :--- | :---: | :---: | :---: |
| `postnorm_res_prenorm_mxfp8` (Sandwich Norm → MXFP8) | `4096 × 1536` | **0.066 ms** | **674.3 GB/s** |
| `fused_swiglu_mxfp8` (`SiLU(gate)*up` → MXFP8) | `4096 × 4608` | **0.285 ms** | **333.7 GB/s** |
| `fused_geglu_mxfp8` (`GELU_tanh(gate)*up` → MXFP8) | `4096 × 4608` | **0.285 ms** | **333.7 GB/s** |
| `vision_qkv_rope_fp8` (Zero-SMEM Register-Only `d=64`) | `4096 × 3072` | **0.187 ms** | **202.3 GB/s** |
| `argmax_f32` (2-Stage Multi-SM `float4`, `M=4`) | `4 × 59392` | **16.2 μs** *(2.0 μs GPU in CUDA Graph)* | **58.5 GB/s** |

---

## Build & Run Tests / Benchmarks

### Requirements
- NVIDIA Blackwell GPU (`sm_120`, RTX 50 series) + CUDA Toolkit 12.8+ / 13.x
- CMake 3.24+, Ninja, MSVC 2022 or GCC/Clang (C++20)

### Build
```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

### Run Numerical Verification Suite (20 Tests vs CPU FP32 / BF16 + CUDA Graph)
```powershell
./build/test_kernels
```
All 20 tests verify exact numerical accuracy (`CosSim >= 0.9992` for MXFP8 GEMM/GEMV/Norms/SwiGLU/GeGLU, `CosSim = 0.999997` for `m16n8k16.bf16` FlashAttention, `CosSim >= 0.9985` for `m16n8k32.e4m3` FP8 FlashAttention, `MaxAbs = 0.000061` for Register-Only Split-KV FlashDecoding, and `MaxAbs = 0.000000` for CUDA-Graph dynamic `dev_kv_offset` replay).

### Run Microbenchmarks
```powershell
./build/bench_kernels
```

### Use in Another CMake Project
```cmake
add_subdirectory(third_party/blackwell-kernels)
target_link_libraries(my_engine PRIVATE blackwell::kernels)
```

---

## Roadmap
- Blackwell native **NVFP4 (`VEC16_UE4M3`, `m16n8k64.e2m1`)** GEMM & W4A16 Decode GEMV
- **Gated Short Convolution (`k=7`)** & Sliding-Window Attention kernels for Hybrid models (e.g. Liquid LFM3)
- `d=128` PTX `m16n8k16.bf16` Causal Prefill FlashAttention

---

## License

MIT License — see [LICENSE](LICENSE).
