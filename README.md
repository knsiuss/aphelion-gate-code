# Aphelion Gate

**Aphelion-Gate-200M** is a specialized bare-metal C++20/CUDA + universal PyTorch/TPU decision-gate engine built to beat >30B general LLMs on domain accuracy and latency across **Tools**, **Skills**, **Security**, and **Math/Logic**.

## Core Capabilities

- **Low-Compute Architecture (`V0` + `v1_modern` + Recurrent Latent-CoT):**
  - Bare-metal `V0` (`gatecore_200m`: 28L GQA + QK-RMSNorm + RoPE + 3:1 SWA + SwiGLU) + Set-Pointer `RouterHead` with shared-weight **Recurrent Latent-CoT (`--think-steps`)** and confidence-threshold **adaptive early-exit (`--halt-threshold`)**.
  - `v1_modern` portable variant adds **Value Residual** (`v` mixed with `v0`) + **Head-wise Gated Attention** + **Muon-AdamW** Newton-Schulz hybrid optimization.
- **3 CUDA Precision Modes & NCCL Fix:**
  - `FP32`, `APHELION_USE_FP16=ON` (SM 75 T4 Tensor Cores + dynamic loss scaling), `APHELION_USE_BF16=ON` (SM 80+ A100/L4).
  - Non-blocking per-worker CUDA streams + `ThreadBarrier` around eval/ckpt eliminate `T4 x2` NCCL hangs.
- **End-to-End Specialized Data & Post-Training Pipeline:**
  - **Curation & Cleaning ([aphelion_data.py](scripts/aphelion_data.py)):** `curate-hf` (GSM8K, xLAM function-calling, prompt-injections, skills) + `gen-decision` (local CoT & Mistral) + `clean-dedup` (NFKC, MinHash 5-gram dedup, strict **13-gram benchmark decontamination**).
  - **Post-Training ([aphelion_posttrain.py](scripts/aphelion_posttrain.py)):** Knowledge Distillation (`distill`), Joint `<think>` CoT + Router SFT (`sft-cot`), Online RLVR/GRPO (`grpo`) with asymmetric security penalties, and Temperature Calibration + INT8 `.apq8` export (`calibrate-export`).
  - **Specialized Benchmark Suite ([aphelion_ops.py](scripts/aphelion_ops.py)):** Head-to-head accuracy, F1-Fail, ECE, and p50/p95 latency comparison vs >30B models (`Qwen2.5-72B`, live OpenAI-compatible APIs, or saved baselines).
- **Universal GPU / CPU / TPU Training:** [aphelion_portable_train.py](scripts/aphelion_portable_train.py) runs across NVIDIA/AMD GPU, CPU, and Cloud TPU (`torch_xla`) with binary `APCK`/`APDS`/`RBIN` compatibility.
- **Formally Verified Property Suites:** [test_properties_cpu.cpp](tests/test_properties_cpu.cpp) (`P6`–`P7`), [test_properties_gpu.cu](tests/test_properties_gpu.cu) (`P1`–`P5`, `P8`–`P10`), and [test_properties_python.py](tests/test_properties_python.py) (`PP1`–`PP7`).

## Repository Layout

```text
llm-gate/
├── CMakeLists.txt
├── include/aphelion/               CUDA core, kernels, V0 & Router headers
├── src/
│   ├── core/                       Arena, calibration, checkpoints, dataloaders
│   ├── kernels/                    Fused RMSNorm, RoPE, SWA Attention, Chunked CE, Cast, AdamW
│   ├── model/                      gate_v0.cu, router_head.cu (Recurrent Latent-CoT)
│   └── *.cu                        train.cu, train_router.cu, generate.cu, infer_router.cu
├── scripts/
│   ├── aphelion_data.py            curate-hf | gen-decision | clean-dedup | tokenizer | pack-*
│   ├── aphelion_portable_train.py  Universal GPU/CPU/TPU (v0/v1_modern + MuonAdamW)
│   ├── aphelion_posttrain.py       distill | sft-cot | grpo | calibrate-export
│   └── aphelion_ops.py             benchmark | eval-shadow | run-wandb | hf-sync
├── tests/
│   ├── test_properties_cpu.cpp     C++ CPU invariants (P6-P7)
│   ├── test_properties_gpu.cu      CUDA kernel/model/recurrent-CoT invariants (P1-P5, P8-P10)
│   ├── test_properties_python.py   Data/dedup/Muon/GRPO/INT8 invariants (PP1-PP7)
│   └── test_parity.cu, gen_oracle.py
└── notebooks/
    ├── a100_pretrain.ipynb         A100 BF16 pretrain + posttrain + benchmark
    ├── kaggle_t4x2_pretrain.ipynb  Kaggle T4 x2 FP16 + NCCL + posttrain + benchmark
    └── tpu_cpu_pretrain.ipynb      Cloud TPU / CPU portable end-to-end
```

## Quickstart

```bash
# 1. Data curation, cleaning, 13-gram benchmark decontamination & packing
python scripts/aphelion_data.py curate-hf --out raw.jsonl --max-per-pillar 2000 --fallback-local
python scripts/aphelion_data.py clean-dedup --input raw.jsonl --out train_clean.jsonl --benchmark-out gold_bench.jsonl --benchmark-ratio 0.1
python scripts/aphelion_data.py tokenizer --input train_clean.jsonl --out tok.json --vocab-size 4096
python scripts/aphelion_data.py pack-pretrain --input train_clean.jsonl --tokenizer tok.json --out train.bin --val-out val.bin
python scripts/aphelion_data.py pack-router --input train_clean.jsonl --tokenizer tok.json --out router.rbin

# 2. Pretrain + Post-Train (GPU / CPU / TPU)
python scripts/aphelion_portable_train.py --mode pretrain --device auto --arch 15m --arch-variant v1_modern --optimizer muon_adamw --shard train.bin --steps 100 --pt-out pretrain.pt
python scripts/aphelion_posttrain.py sft-cot --ckpt pretrain.pt --dataset train_clean.jsonl --tokenizer tok.json --think-steps 3 --steps 50 --out sft.pt
python scripts/aphelion_posttrain.py grpo --ckpt sft.pt --dataset train_clean.jsonl --tokenizer tok.json --think-steps 3 --steps 30 --out rl.pt
python scripts/aphelion_posttrain.py calibrate-export --ckpt rl.pt --val-dataset gold_bench.jsonl --tokenizer tok.json --out final.apq8

# 3. Benchmark vs >30B Baselines & Run Tests
python scripts/aphelion_ops.py benchmark --dataset gold_bench.jsonl --pt-ckpt final.apq8 --tokenizer tok.json --halt-threshold 0.85
python tests/test_properties_python.py
```
