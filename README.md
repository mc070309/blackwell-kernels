# blackwell-kernels

Zero-dependency **C++20 / CUDA 20** operator library targeting **NVIDIA Blackwell (`sm_120a`, RTX 50 series)** GPUs.

Extracted and generalized from production inference engines built for Blackwell — [`depthpro2-cuda`](https://github.com/mc070309/depthpro2-cuda) (Apple Depth Pro 2 MXFP8 + FP8 Ring KV), [`molmo3-cuda`](https://github.com/mc070309/molmo3-cuda) (Molmo3-8B Hybrid NVFP4+MXFP8), [`lfm3-cuda`](https://github.com/mc070309/lfm3-cuda) (LFM3-1.7B Tri-Hybrid), [`glm-ocr-cuda`](https://github.com/mc070309/glm-ocr-cuda) (GLM-OCR + MTP-3), and [`eg2-cuda`](https://github.com/mc070309/eg2-cuda) (EmbeddingGemma 2) — so new model backends can drop in battle-tested `sm_120a` kernels via CMake `add_subdirectory` or `FetchContent`.

---

## Included Operators

| Module | Header | Highlights |
| :--- | :--- | :--- |
| **Blackwell Native NVFP4** | `blackwell/nvfp4.hpp` | Native **`CUDA_R_4F_E2M1` + `VEC16_UE4M3`** 16-elem micro-scaling + FP32 global scale quantizers (BF16/F32), `128×4` swizzle indexing, and `cvt.rn.f16x2.e2m1x2` unpackers |
| **Blackwell OCP MXFP8** | `blackwell/mxfp8.hpp` | Native `VEC32_UE8M0` `128×4` swizzle indexing, 4-instruction IEEE-754 UE8M0 exponent quantizer, dynamic/static quantizers, and trailing row zero-pad |
| **GEMM & Decode GEMV** | `blackwell/gemm.hpp` | Heuristic-cached `cuBLASLt` **BF16 / MXFP8 / NVFP4** GEMM (up to **`239.6 TF/s`**), **128-bit `uint4` W4A16 NVFP4 Decode GEMV (`347.1 GB/s` L2-cold GDDR7)**, and **W8A16 MXFP8 Decode GEMV (`M = 1..8`)** |
| **Zero-Quant Fused Norms** | `blackwell/norm.hpp` | `RMSNorm`, Sandwich/Pre-Norm `PostNorm+Res+PreNorm` writing **MXFP8 directly** (any `dim % 32 == 0`, zero-SMEM register fast paths for `1024 / 1536 / 2048`), `LayerNorm+GELU_erf`, and `MTP ConcatNorm` |
| **Zero-Quant Activations** | `blackwell/activation.hpp` | Fused `SwiGLU` and `GeGLU` (BF16 & direct MXFP8 output) |
| **Tensor Core FlashAttention** | `blackwell/attention.hpp` | Hand-written PTX `mma.sync.aligned.m16n8k16.bf16` (`d=64` Bidir), **`m16n8k32.e4m3` FP8 FlashAttention with pre-transposed MMA-packed `s_vt` (`d=64` Bidir/Rectangular-Batched & `d=128` Causal GQA, `41.2 TF/s`) → direct MXFP8 output**, and **Zero-SMEM Register-Only 32-Split GQA FlashDecoding (`d=128`, `M = 1..8`, CUDA-Graph dynamic `dev_kv_offset`)** |
| **2D / 3D RoPE + KV Write** | `blackwell/rope.hpp` | **Zero-SMEM Register-Only** 2D Axial Split-Half RoPE (`d=64`, optional `q_norm`/`k_norm`, BF16 & FP8) and 1D/3D Interleaved M-RoPE + `uint2` KV Cache scatter (CUDA-Graph dynamic `dev_kv_offset`) |
| **Memory & IO Primitives** | `blackwell/arena.hpp`, `safetensors.hpp`, `sampling.hpp` | Zero-fragmentation RAII `GpuArena` bump allocator, zero-dependency C++20 Safetensors reader (BF16/F16/F32), embedding lookup, and **2-stage multi-SM `float4` GPU argmax** (CUDA-Graph safe) |

---

## Microbenchmarks (NVIDIA GeForce RTX 5060 Laptop GPU, Blackwell `sm_120`, 26 SMs, 8 GB GDDR7)

All numbers below are directly measured by `build/bench_kernels` (L2-cold GDDR7 rotation for Decode GEMV):

### 1. Compute-Bound GEMM (`cuBLASLt` BF16 vs MXFP8 `VEC32_UE8M0` vs NVFP4 `VEC16_UE4M3`)

| Shape (`M × N × K`) | BF16 | Blackwell MXFP8 | **Blackwell NVFP4** | NVFP4 vs BF16 |
| :--- | :---: | :---: | :---: | :---: |
| `1024 × 4096 × 1024` (ViT MLP) | `34.3 TF/s` | `101.7 TF/s` | **`136.0–189.4 TF/s`** | **3.96–5.92×** |
| `4096 × 8192 × 1024` (ViT Fused GateUp) | `31.4 TF/s` | `106.6 TF/s` | **`180.9–201.7 TF/s`** | **5.75–6.06×** |
| `1024 × 12288 × 4096` (8B Prefill MLP) | `30.5 TF/s` | `109.7 TF/s` | **`211.9–214.8 TF/s`** | **6.35–6.94×** |
| `2048 × 4096 × 4096` (Large 4K Square) | `31.9 TF/s` | `110.9 TF/s` | **`239.6 TF/s`** | **7.52×** |

### 2. Memory-Bound Decode GEMV (L2-Cold GDDR7: BF16 vs W8A16 MXFP8 vs W4A16 NVFP4)

*(Theoretical traffic: BF16 `2.00 B/param` &rarr; MXFP8 `1.03125 B/param` &rarr; NVFP4 `0.5625 B/param`.)*

| Workload (`N × K`, `M`) | Baseline | Upgraded Kernel | Speedup |
| :--- | :---: | :---: | :---: |
| LLM MLP `9216 × 1536` (`M = 1`) | BF16 `0.092 ms (306.7 GB/s)` | **W8A16 MXFP8 `0.044 ms (329.1 GB/s)`** | **2.08×** |
| MTP-3 Verify `9216 × 1536` (`M = 4`) | BF16 `0.105 ms (268.9 GB/s)` | **W8A16 MXFP8 `0.047 ms (309.7 GB/s)`** | **2.23×** |
| LM Head `59392 × 1536` (`M = 1`, FP32 out) | BF16 `0.535 ms (340.9 GB/s)` | **W8A16 MXFP8 `0.265 ms (355.3 GB/s)`** | **2.02×** |
| **8B MLP `12288 × 4096` (`M = 1`)** | W8A16 `0.179 ms (289.7 GB/s)` | **W4A16 NVFP4 `0.082 ms (347.1 GB/s)`** | **2.20×** *(vs MXFP8)* |
| **8B Proj `4096 × 4096` (`M = 1`)** | W8A16 `0.053 ms (324.9 GB/s)` | **W4A16 NVFP4 `0.030 ms (317.0 GB/s)`** | **1.79×** *(vs MXFP8)* |

### 3. PTX Tensor Core FlashAttention & Split-KV FlashDecoding

| Kernel | Config | Throughput / Bandwidth | Speedup |
| :--- | :--- | :---: | :---: |
| `bidir_flash_attn_bf16` (`m16n8k16.bf16`) | `d=64, H=16, N=4096` | 2.610 ms (`26.3 TF/s`) | 1.00× |
| `bidir_flash_attn_fp8_mxfp8_out` (`m16n8k32.e4m3` + `s_vt`) | `d=64, H=16, N=4096` (emits MXFP8 directly) | **1.667 ms (`41.2 TF/s`)** | **1.57×** |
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

### Run Numerical Verification Suite (23 Tests vs CPU FP32 / BF16 + CUDA Graph)
```powershell
./build/test_kernels
```
All 23 tests verify exact numerical accuracy (`CosSim = 0.9910` for **NVFP4 `VEC16_UE4M3` GEMM**, `CosSim = 0.9951–0.9959` for **128-bit `uint4` W4A16 NVFP4 GEMV**, `CosSim >= 0.9992` for MXFP8 GEMM/GEMV/Norms/SwiGLU/GeGLU, `CosSim = 0.999997` for `m16n8k16.bf16` FlashAttention, `CosSim >= 0.9985` for `m16n8k32.e4m3` FP8 FlashAttention, `MaxAbs = 0.000061` for Register-Only Split-KV FlashDecoding, and `MaxAbs = 0.000000` for CUDA-Graph dynamic `dev_kv_offset` replay).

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
- [x] Blackwell native **NVFP4 (`VEC16_UE4M3`, `m16n8k64.e2m1`)** GEMM & 128-bit `uint4` W4A16 Decode GEMV (shipped!)
- [ ] **Gated Short Convolution (`k=7`)** & Sliding-Window Ring-Buffer FlashDecoding (from [`lfm3-cuda`](https://github.com/mc070309/lfm3-cuda))
- [ ] Block-Bidirectional & `d=72` PTX `m16n8k16.bf16` Prefill FlashAttention (from [`molmo3-cuda`](https://github.com/mc070309/molmo3-cuda))

---

## License

MIT License — see [LICENSE](LICENSE).
