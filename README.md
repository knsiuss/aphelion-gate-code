# Aphelion Gate

**Aphelion-Gate-200M** is a bare-metal C++20/CUDA decision-gate backbone (`V0Config::gatecore_200m`, 28L GQA + QK-RMSNorm + RoPE + 3:1 SWA + SwiGLU) paired with a calibrated Set-Pointer Router Head (`RouterHead`), plus a universal **GPU / CPU / TPU** PyTorch fallback trainer.

## Key Engineering Highlights

- **3 Precision Modes (CMake toggles):**
  - **FP32 (Default):** Reference precision for parity validation.
  - **FP16 (`-DAPHELION_USE_FP16=ON`):** Tensor Core compute (`__half`) for SM 75 (`T4 x2`) with automatic dynamic loss scaling (`65536` init, overflow skip/halving).
  - **BF16 (`-DAPHELION_USE_BF16=ON`):** Native BF16 (`__nv_bfloat16`) for SM 80+ (`A100`, `L4`).
- **Kernel & Memory Optimizations:**
  - Fused residual add + RMSNorm (`rmsnorm_residual_forward`).
  - Precomputed RoPE `cos`/`sin` tables (`rope_precompute_cos_sin`) eliminating per-element `powf/sinf/cosf` loops.
  - Inference/eval-only `chunked_ce_forward_only` (`v0_forward_loss`) + zero-grad inference arena (`alloc_grads=false`, `training=false`).
  - Direct in-place `d_w_emb` accumulation inside chunked CE backward (`-201 MiB` scratch eliminated).
  - Deadlock-free multi-GPU NCCL (`cudaStreamNonBlocking` per worker + `ThreadBarrier` around eval/checkpoint + shard `skip`).
- **4-Pillar First Decision Dataset:** Generates verifiable decision training/eval scenarios covering **Tools**, **Skills**, **Security**, and **Math/Logic**.
- **Formally Verified Property Suite:** `tests/test_properties_cpu.cpp` (`P6`, `P7`) and `tests/test_properties_gpu.cu` (`P1`–`P5`, `P8`, `P9`), covering all fixed invariants (`V-1` through `V-8`).

## Repository Structure

```text
llm-gate/
├── CMakeLists.txt
├── include/aphelion/
│   ├── arena.hpp, cuda_utils.hpp, precision.hpp, tensor.hpp
│   ├── kernels.hpp, model_v0.hpp, router_head.hpp
│   ├── calibration.hpp, checkpoint.hpp, router_checkpoint.hpp
│   └── dataloader.hpp, router_dataloader.hpp
├── src/
│   ├── core/          arena.cu, calibration.cpp, checkpoint.cpp, dataloader.cpp,
│   │                  router_checkpoint.cpp, router_dataloader.cpp
│   ├── kernels/       adamw.cu, attention.cu, cast.cu, gemm.cu, grad_clip.cu,
│   │                  loss_chunked.cu, rmsnorm.cu, rope_qknorm.cu, swiglu.cu
│   ├── model/         gate_v0.cu, router_head.cu
│   └── *.cu           train.cu, train_router.cu, generate.cu, infer_router.cu
├── scripts/
│   ├── aphelion_data.py            tokenizer | gen-decision (4-pillar) | pack-pretrain | pack-router
│   ├── aphelion_ops.py             eval-shadow | run-wandb | hf-sync
│   └── aphelion_portable_train.py  Universal GPU / CPU / TPU trainer
├── tests/
│   ├── test_properties_cpu.cpp     Host dataloader & calibration property tests
│   ├── test_properties_gpu.cu      Kernel fusion, causality, equivariance & ckpt property tests
│   ├── test_parity.cu              FP32 PyTorch oracle parity test
│   └── gen_oracle.py               Reference PyTorch parity generator
└── notebooks/
    ├── a100_pretrain.ipynb         A100 SM 80 BF16 workflow
    ├── kaggle_t4x2_pretrain.ipynb  Kaggle T4 x2 FP16 + NCCL workflow
    └── tpu_cpu_pretrain.ipynb      Universal TPU / CPU / GPU portable workflow
```

## Quickstart

### 1. Build & Verify Property Gate (CUDA)

```bash
# Kaggle T4 x2 (FP16 + NCCL):
cmake -S . -B build_t4 -DAPHELION_USE_FP16=ON -DAPHELION_USE_NCCL=ON -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build_t4 -j$(nproc)
./build_t4/test_properties_cpu && ./build_t4/test_properties_gpu

# A100 / L4 (native BF16):
cmake -S . -B build_bf16 -DAPHELION_USE_BF16=ON -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build_bf16 -j$(nproc)
./build_bf16/test_properties_cpu && ./build_bf16/test_properties_gpu
```

### 2. Build 4-Pillar Decision Dataset & Shards (Any OS)

```bash
python scripts/aphelion_data.py gen-decision --out decision.jsonl --count 4000 --pillars all --mode local
python scripts/aphelion_data.py tokenizer --input decision.jsonl --out tok.json --vocab-size 4096
python scripts/aphelion_data.py pack-pretrain --input decision.jsonl --tokenizer tok.json --out train.bin --val-out val.bin
python scripts/aphelion_data.py pack-router --input decision.jsonl --tokenizer tok.json --out router_train.rbin --val-out router_val.rbin
```

### 3. Universal Training (GPU / CPU / TPU)

```bash
python scripts/aphelion_portable_train.py --mode pretrain --device auto --arch 15m --shard train.bin --steps 100
python scripts/aphelion_portable_train.py --mode router --device auto --arch 15m --shard router_train.rbin --steps 100
```
