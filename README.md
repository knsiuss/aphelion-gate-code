# Aphelion Gate

**Aphelion-Gate-200M** is a specialized bare-metal C++20/CUDA + universal GPU/CPU/TPU decision engine built to beat **2026 >30B general LLMs** (`Qwen3-235B-A22B`, `Qwen3-Next-80B-A3B`, `Qwen3-32B`, `DeepSeek-V4.1-Flash`, `Gemma-4-31B`, `Llama-4`) on **Tools, Skills, Security, and Math/Logic** with ultra-low latency and VRAM.

## Key Innovations (2026 Edition)

- **Two Cohesive Model Variants ([aphelion_portable_train.py](scripts/aphelion_portable_train.py)):**
  - **`v0` (Bare-Metal C++/CUDA Parity):** 28L GQA + QK-RMSNorm + RoPE + 3:1 SWA + SwiGLU + Set-Pointer `RouterHead` with zero-extra-param **Recurrent Latent-CoT (`--think-steps`)** & true 1x-backbone adaptive early-exit (`--halt-threshold`), binary-compatible with `APCK`/`RCKP`.
  - **`v2_2026` (Frontier Portable):** **3:1 Hybrid Linear Gated DeltaNet + Global Gated Attention** + **DeepSeek-style mHC (`n=2` Sinkhorn-Knopp doubly-stochastic streams)** + **Value Residual** + **MTP (`t+2`) auxiliary head** (**0 ms inference overhead**) + **Muon-AdamW** optimizer.
- **3 Precision Modes + Deadlock-Free Multi-GPU:** `FP32`, `APHELION_USE_FP16=ON` (SM 75 T4 Tensor Cores + dynamic loss scaling), `APHELION_USE_BF16=ON` (SM 80+ A100/L4), per-rank `cudaStreamNonBlocking`, and `ThreadBarrier`.
- **2026 Data Curation & Zero-Leakage Cleaning ([aphelion_data.py](scripts/aphelion_data.py)):**
  - `curate-hf` adapters for `nvidia/When2Call`, `open-r1/s1K-1.1` (DeepSeek-R1 trajectories), `S-Labs/prompt-injection-dataset`, `glaiveai/glaive-function-calling-v2`, `openai/gsm8k`, plus cross-pillar adversarial cases.
  - `clean-dedup`: Unicode NFKC cleaning, MinHash 5-gram dedup, and strict normalized + 13-gram(prompt+options) + MinHash benchmark decontamination.
- **Complete Post-Training ([aphelion_posttrain.py](scripts/aphelion_posttrain.py)) & 2026 Cascade Benchmark ([aphelion_ops.py](scripts/aphelion_ops.py)):**
  - `harvest-teacher` (Qwen3-235B / DeepSeek-V4.1 soft-logits + hard-negative mining), `distill` (`T^2 * KL + CE`), `sft-cot`, `grpo` (Schulman unbiased `k3` non-negative KL + asymmetric security penalty), and `calibrate-export` (simultaneous INT8 `.apq8` + bare-metal C++ `.rckpt`).
  - `benchmark`: Compares Accuracy, Security Fail-F1, ECE, and p50/p95 ms against 2026 baselines & live OpenAI-compatible APIs, with `--escalate-threshold` selective cascade evaluation.
- **Automated Property Suites & CI:** [test_properties_cpu.cpp](tests/test_properties_cpu.cpp) (`P6`–`P7`), [test_properties_gpu.cu](tests/test_properties_gpu.cu) (`P1`–`P5`, `P8`–`P11`), [test_properties_python.py](tests/test_properties_python.py) (`PP1`–`PP11`), and GitHub Actions CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)).

## Quickstart

- **All-in-One Cloud / Local Notebook (Zero to Production):** [notebooks/aphelion_end2end_2026.ipynb](notebooks/aphelion_end2end_2026.ipynb) (auto-detects `T4 x2` FP16+NCCL, `A100` BF16, `TPU` `torch_xla`, or `CPU`).

```bash
# 1. Data curation (2026 HF datasets + cross-pillar adversarial) & clean benchmark split
python scripts/aphelion_data.py curate-hf --out raw.jsonl --max-per-pillar 2000 --pillars all --fallback-local
python scripts/aphelion_data.py clean-dedup --input raw.jsonl --out train_clean.jsonl --benchmark-out gold_bench.jsonl --benchmark-ratio 0.1
python scripts/aphelion_data.py tokenizer --input train_clean.jsonl --out tok.json --vocab-size 4096
python scripts/aphelion_data.py pack-pretrain --input train_clean.jsonl --tokenizer tok.json --out train.bin --val-out val.bin
python scripts/aphelion_data.py pack-router --input train_clean.jsonl --tokenizer tok.json --out router.rbin

# 2. Pretrain (v2_2026 GPU/CPU/TPU) -> Harvest Teacher -> Post-Train -> Export INT8 & Benchmark
python scripts/aphelion_portable_train.py --mode pretrain --device auto --arch 15m --arch-variant v2_2026 --optimizer muon_adamw --mtp-weight 0.2 --shard train.bin --steps 100 --pt-out pretrain.pt
python scripts/aphelion_posttrain.py harvest-teacher --dataset train_clean.jsonl --offline-demo --out teacher_logits.jsonl
python scripts/aphelion_posttrain.py distill --ckpt pretrain.pt --arch-variant v2_2026 --shard router.rbin --teacher-logits teacher_logits.jsonl --think-steps 3 --steps 40 --out distill.pt
python scripts/aphelion_posttrain.py sft-cot --ckpt distill.pt --arch-variant v2_2026 --dataset train_clean.jsonl --tokenizer tok.json --think-steps 3 --steps 40 --out sft.pt
python scripts/aphelion_posttrain.py grpo --ckpt sft.pt --arch-variant v2_2026 --dataset train_clean.jsonl --tokenizer tok.json --think-steps 3 --steps 30 --out rl.pt
python scripts/aphelion_posttrain.py calibrate-export --ckpt rl.pt --arch-variant v2_2026 --val-dataset gold_bench.jsonl --tokenizer tok.json --out final.apq8
python scripts/aphelion_ops.py benchmark --dataset gold_bench.jsonl --pt-ckpt final.apq8 --tokenizer tok.json --halt-threshold 0.85 --escalate-threshold 0.70
```
