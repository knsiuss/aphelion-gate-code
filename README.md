# Aphelion Gate

200M decision-gate engine: Apache GPU C++/CUDA backbone + Set-Pointer decision head.
Pure-binary training/inference; Python lives only in `data/` and `tests/gen_oracle.py`.

## Struktur

```
llm-gate/
├── CMakeLists.txt              Multi-SM (75/80/89/90) + FP32/BF16 toggle
├── configs/
│   ├── proxy_15m.hpp           6L, d=256 — Gate 0 parity + overfit on a single T4
│   ├── gate_200m_v0.hpp        27L, d=768 — Control arm (n=1)
│   └── gate_200m_v1a.hpp       27L, d=768 — mHC n=2 + 3:1 SWA + Set-Pointer
├── include/aphelion/
│   ├── cuda_utils.hpp          CUDA_CHECK, CUBLAS_CHECK, DType alias
│   ├── tensor.hpp              Non-owning TensorView
│   ├── arena.hpp               Static GPU arena (single cudaMalloc)
│   ├── binary_format.hpp       1024B headers for .bin and .dbin
│   └── c_api.h                 Pure C ABI (aphelion_load/decide/free)
├── src/
│   ├── core/                   arena, dataloader, checkpoint, scheduler
│   ├── kernels/                G0: rmsnorm rope_qknorm swiglu gemm attention
│   │                           loss_chunked adamw
│   │                           G1+: mhc set_pointer loss_decision muon
│   ├── model/                  gate_v0 (Control), gate_v1a (mHC + Set-Pointer)
│   ├── inference/              engine (1-pass + JSON hook), gguf_export
│   └── train.cu                Training loop + loss/MFU logging
├── data/                       Offline Python: tokenizer, pack .bin/.dbin, synthetic SAB
├── tests/                      gen_oracle.py, test_parity.cu, test_determinism.cu
├── eval/                       calibrate.cu (4 temps), bench_suite.py + ECE
└── notebooks/runner.ipynb      Thin 3-cell runner for Kaggle T4x2 / Colab
```

## Gate status

- **G0** — only phase in scope right now. Nothing under `[G1+]` gets implemented
  before parity, overfit, and determinism all pass.
- **G1+** — files exist as documented stubs so the tree is complete. Do not fill
  them in before G0 is green.

## Build (local, then pull on cloud)

```bash
cmake -B build -DAPH_DTYPE=FP32 && cmake --build build -j
./build/aphelion_train --config configs/proxy_15m.hpp --steps 200
```

T4 is FP32-only (`-DAPH_DTYPE=FP32`). BF16 belongs to sm_80+ only.
