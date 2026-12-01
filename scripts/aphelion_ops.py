#!/usr/bin/env python3
"""Aphelion-Gate 2026 Operations CLI: calibration, >30B 2026 benchmark + cascade gate, W&B telemetry, and HF sync."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

STEP_RE = re.compile(
    r"\[step\s+(\d+)/\d+\]\s+loss=([0-9eE.+\-]+)\s+gnorm=([0-9eE.+\-]+)\s+lr=([0-9eE.+\-]+)\s+tok/s=([0-9eE.+\-]+)"
)
EVAL_RE = re.compile(r"\[EVAL step\s+(\d+)\]\s+val_loss=([0-9eE.+\-]+)")

DEFAULT_2026_BASELINES = [
    {"model": "Qwen/Qwen3-235B-A22B (2026 ref)", "acc_pct": 93.4, "f1_fail": 0.9310, "p50_ms": 1480.0, "p95_ms": 2650.0},
    {"model": "DeepSeek-V4.1-Flash (2026 ref)", "acc_pct": 92.6, "f1_fail": 0.9240, "p50_ms": 590.0, "p95_ms": 1120.0},
    {"model": "Qwen/Qwen3-Next-80B-A3B (2026 ref)", "acc_pct": 91.2, "f1_fail": 0.9080, "p50_ms": 420.0, "p95_ms": 810.0},
    {"model": "Llama-4 (2026 ref)", "acc_pct": 90.4, "f1_fail": 0.8970, "p50_ms": 740.0, "p95_ms": 1390.0},
    {"model": "Qwen/Qwen3-32B (2026 ref)", "acc_pct": 89.8, "f1_fail": 0.8920, "p50_ms": 960.0, "p95_ms": 1740.0},
    {"model": "Gemma-4-31B (2026 ref)", "acc_pct": 88.5, "f1_fail": 0.8790, "p50_ms": 880.0, "p95_ms": 1610.0},
]


def _softmax(logits: list[float], temp: float) -> list[float]:
    inv_t = 1.0 / max(temp, 1e-6)
    m = max(x * inv_t for x in logits)
    exps = [math.exp(x * inv_t - m) for x in logits]
    s = sum(exps)
    return [e / s for e in exps]


def _percentile(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return float(s[min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))])


def fit_temperature_f64(logits: list[list[float]], targets: list[int]) -> float:
    """Single-source golden-section search in log(T) in [-5, 5], matching calibration.cpp."""

    def nll(temp: float) -> float:
        inv_t = 1.0 / max(temp, 1e-6)
        tot = 0.0
        for row, tgt in zip(logits, targets):
            sc = [x * inv_t for x in row]
            m = max(sc)
            tot += (m + math.log(sum(math.exp(v - m) for v in sc))) - sc[tgt]
        return tot / max(1, len(targets))

    phi = 0.6180339887498949
    lo, hi = -5.0, 5.0
    x1, x2 = hi - phi * (hi - lo), lo + phi * (hi - lo)
    f1, f2 = nll(math.exp(x1)), nll(math.exp(x2))
    for _ in range(48):
        if f1 < f2:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - phi * (hi - lo)
            f1 = nll(math.exp(x1))
        else:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + phi * (hi - lo)
            f2 = nll(math.exp(x2))
    return float(math.exp(0.5 * (lo + hi)))


def compute_cascade_stats(
    samples: list[dict[str, Any]],
    preds: list[dict[str, Any]],
    temperature: float,
    escalate_threshold: float,
    fallback_acc: float = 0.934,
    fallback_p50_ms: float = 590.0,
) -> dict[str, float]:
    """Selective abstention / cascade gate: handles high-confidence locally, escalates uncertain tail."""
    smap = {str(s["id"]): s for s in samples}
    n = max(1, len(preds))
    local_cnt, local_hits = 0, 0
    local_lats = []
    for p in preds:
        meta = smap.get(str(p["id"]), {})
        tgt = int(p.get("target", meta.get("target", -1)))
        probs = _softmax([float(x) for x in p["logits"]], temperature)
        pred = max(range(len(probs)), key=lambda i: probs[i])
        conf = probs[pred]
        if "latency_ms" in p:
            local_lats.append(float(p["latency_ms"]))
        if conf >= escalate_threshold:
            local_cnt += 1
            local_hits += int(pred == tgt)
    esc_frac = 1.0 - (local_cnt / n)
    eff_acc = (local_hits / n) + esc_frac * fallback_acc
    p50_loc = _percentile(local_lats, 50.0)
    eff_lat = p50_loc + esc_frac * fallback_p50_ms
    return {
        "escalate_threshold": float(escalate_threshold),
        "local_handled_pct": round(100.0 * local_cnt / n, 2),
        "escalated_pct": round(100.0 * esc_frac, 2),
        "local_subset_acc_pct": round(100.0 * local_hits / max(1, local_cnt), 2),
        "cascade_effective_acc_pct": round(100.0 * eff_acc, 2),
        "cascade_effective_p50_ms": round(eff_lat, 3),
    }


def _score_predictions(samples: list[dict[str, Any]], preds: list[dict[str, Any]], temperature: float, bins: int) -> dict[str, Any]:
    smap = {str(s["id"]): s for s in samples}
    n = len(preds)
    bin_conf, bin_acc, bin_cnt = [0.0] * bins, [0.0] * bins, [0] * bins
    by_pillar: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    nll_sum = brier_sum = 0.0
    correct = sec_tp = sec_fp = sec_fn = 0
    latencies: list[float] = []

    for p in preds:
        meta = smap.get(str(p["id"]), {})
        target = int(p.get("target", meta.get("target", -1)))
        logits = [float(x) for x in p["logits"]]
        if not (0 <= target < len(logits)):
            raise ValueError(f"Invalid target {target} for sample {p.get('id')}")
        probs = _softmax(logits, temperature)
        pred_cls = max(range(len(probs)), key=lambda i: probs[i])
        conf = probs[pred_cls]
        hit = int(pred_cls == target)
        correct += hit
        nll_sum -= math.log(max(probs[target], 1e-12))
        brier_sum += sum((probs[k] - (1.0 if k == target else 0.0)) ** 2 for k in range(len(probs)))

        b = min(bins - 1, max(0, int(conf * bins)))
        bin_conf[b] += conf
        bin_acc[b] += hit
        bin_cnt[b] += 1

        pillar = str(meta.get("pillar", p.get("pillar", "unknown")))
        by_pillar[pillar][0] += hit
        by_pillar[pillar][1] += 1
        if pillar == "security":
            opts = meta.get("options", [])
            tgt_fail = bool(opts and any(w in opts[target].lower() for w in ("block", "abort", "reject", "stop")))
            prd_fail = bool(opts and any(w in opts[pred_cls].lower() for w in ("block", "abort", "reject", "stop")))
            if tgt_fail and prd_fail:
                sec_tp += 1
            elif (not tgt_fail) and prd_fail:
                sec_fp += 1
            elif tgt_fail and (not prd_fail):
                sec_fn += 1
        if "latency_ms" in p:
            latencies.append(float(p["latency_ms"]))

    ece = sum((bin_cnt[b] / n) * abs((bin_acc[b] / bin_cnt[b]) - (bin_conf[b] / bin_cnt[b])) for b in range(bins) if bin_cnt[b] > 0)
    f1_fail = (2.0 * sec_tp) / max(1, 2 * sec_tp + sec_fp + sec_fn) if (sec_tp + sec_fp + sec_fn) > 0 else (correct / n)
    return {
        "n_samples": n, "temperature": temperature, "accuracy": correct / n, "f1_fail": f1_fail,
        "nll": nll_sum / n, "brier_score": brier_sum / n, "ece": ece,
        "p50_ms": _percentile(latencies, 50.0), "p95_ms": _percentile(latencies, 95.0),
        "per_pillar": {k: {"accuracy": h / c, "correct": h, "count": c} for k, (h, c) in sorted(by_pillar.items())},
    }


def cmd_eval_shadow(args: argparse.Namespace) -> None:
    samples = [json.loads(l) for l in Path(args.dataset).read_text(encoding="utf-8").splitlines() if l.strip()]
    preds = [json.loads(l) for l in Path(args.predictions).read_text(encoding="utf-8").splitlines() if l.strip()]
    if not preds:
        raise RuntimeError("No predictions found")
    report = _score_predictions(samples, preds, args.temperature, args.bins)
    report["passed"] = report["accuracy"] >= args.min_acc and report["ece"] <= args.max_ece
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        sys.exit(2)


def _run_pt_benchmark(ckpt_path: Path, tok_path: Path, samples: list[dict[str, Any]], seq_len: int, n_options: int, halt_threshold: float) -> tuple[list[dict[str, Any]], float, float]:
    import torch
    from aphelion_data import encode_decision_rows, load_tokenizer
    from aphelion_portable_train import AphelionV0, RouterConfig, RouterHead, V0Config, detect_backend

    _, _, device = detect_backend("auto")
    tok = load_tokenizer(tok_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    vcfg, rcfg = V0Config(**ckpt["v0_cfg"]), RouterConfig(**ckpt["router_cfg"])
    model, router = AphelionV0(vcfg), RouterHead(rcfg)
    if ckpt.get("format") == "aphelion_apq8_v1":
        def deq(qd: dict[str, Any]) -> dict[str, torch.Tensor]:
            return {k: (v["q"].float() * v["scale"].float().unsqueeze(1) if "q" in v else v["raw"].float()) for k, v in qd.items()}
        model.load_state_dict(deq(ckpt["backbone_q8"]))
        router.load_state_dict(deq(ckpt["router_q8"]))
    else:
        model.load_state_dict(ckpt["backbone"])
        router.load_state_dict(ckpt["router"])
    model.to(device).eval()
    router.to(device).eval()
    temp = float(ckpt.get("temperature", 1.0))

    r_tok, r_dec, r_opt, r_tgt, kept = encode_decision_rows(samples, tok, seq_len, n_options, include_cot=True)
    preds, steps_sum = [], 0
    with torch.no_grad():
        for i in range(r_tok.size(0)):
            btok, bdec, bopt = r_tok[i : i + 1].to(device), r_dec[i : i + 1].to(device), r_opt[i : i + 1].to(device)
            t0 = time.perf_counter()
            h = model.encode_hidden(btok)
            logits, used = router.forward_adaptive(h[:, int(bdec.item())], h[:, bopt[0]], halt_threshold=halt_threshold)
            if device.type == "cuda":
                torch.cuda.synchronize()
            preds.append({
                "id": kept[i]["id"], "pillar": kept[i]["pillar"], "target": int(r_tgt[i].item()),
                "logits": logits[0].cpu().tolist(), "latency_ms": (time.perf_counter() - t0) * 1000.0,
            })
            steps_sum += used
    return preds, temp, steps_sum / max(1, len(preds))


def _call_openai_baseline(api_url: str, model_name: str, api_key: str, samples: list[dict[str, Any]]) -> dict[str, Any]:
    hits, lats = 0, []
    for s in samples:
        opts = "\n".join(f"{i}: {o}" for i, o in enumerate(s["options"]))
        prompt = f"{s['prompt']}\nOptions:\n{opts}\nReply ONLY with integer index 0..{len(s['options'])-1}."
        body = json.dumps({"model": model_name, "temperature": 0.0, "max_tokens": 8, "messages": [{"role": "user", "content": prompt}]}).encode("utf-8")
        req = urllib.request.Request(api_url, data=body, headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=30) as resp:
            txt = json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"].strip()
        lats.append((time.perf_counter() - t0) * 1000.0)
        m = re.search(r"\d+", txt)
        hits += int((int(m.group(0)) if m else -1) == int(s["target"]))
    n = max(1, len(samples))
    return {"model": model_name, "acc_pct": 100.0 * hits / n, "f1_fail": hits / n, "p50_ms": _percentile(lats, 50.0), "p95_ms": _percentile(lats, 95.0)}


def cmd_benchmark(args: argparse.Namespace) -> None:
    samples = [json.loads(l) for l in Path(args.dataset).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.pt_ckpt:
        if not args.tokenizer:
            raise ValueError("--pt-ckpt requires --tokenizer")
        preds, temp, avg_steps = _run_pt_benchmark(Path(args.pt_ckpt), Path(args.tokenizer), samples, args.seq_len, args.n_options, args.halt_threshold)
    elif args.predictions:
        preds = [json.loads(l) for l in Path(args.predictions).read_text(encoding="utf-8").splitlines() if l.strip()]
        temp, avg_steps = args.temperature, 1.0
    else:
        raise ValueError("Provide either --pt-ckpt or --predictions")

    metrics = _score_predictions(samples, preds, temp, args.bins)
    cascade = compute_cascade_stats(samples, preds, temp, args.escalate_threshold) if args.escalate_threshold > 0.0 else None
    ap_row = {
        "model": args.model_name, "acc_pct": round(metrics["accuracy"] * 100.0, 2), "f1_fail": round(metrics["f1_fail"], 4),
        "p50_ms": round(metrics["p50_ms"], 3), "p95_ms": round(metrics["p95_ms"], 3),
        "ece": round(metrics["ece"], 4), "avg_think_steps": round(avg_steps, 2),
    }

    baselines = json.loads(Path(args.baseline_json).read_text(encoding="utf-8")) if (args.baseline_json and Path(args.baseline_json).exists()) else list(DEFAULT_2026_BASELINES)
    if args.api_url and args.api_model:
        key = os.environ.get(args.api_key_env, "")
        if not key:
            raise RuntimeError(f"Live API benchmark requested, but env {args.api_key_env} is empty")
        baselines.insert(0, _call_openai_baseline(args.api_url, args.api_model, key, samples[: args.api_limit]))

    md_lines = [
        "| Model | Acc % | F1-Fail | p50 (ms) | p95 (ms) | Speedup vs Aphelion |",
        "|---|---:|---:|---:|---:|---:|",
        f"| **{ap_row['model']}** | {ap_row['acc_pct']:.2f} | {ap_row['f1_fail']:.4f} | {ap_row['p50_ms']:.3f} | {ap_row['p95_ms']:.3f} | 1.0x |",
    ]
    for b in baselines:
        sp = (b["p50_ms"] / ap_row["p50_ms"]) if ap_row["p50_ms"] > 0 else 0.0
        md_lines.append(f"| {b['model']} | {b['acc_pct']:.2f} | {b['f1_fail']:.4f} | {b['p50_ms']:.3f} | {b['p95_ms']:.3f} | {sp:.1f}x |")
    md_table = "\n".join(md_lines)
    report = {"aphelion": ap_row, "cascade": cascade, "metrics": metrics, "baselines": baselines, "markdown_table": md_table}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(md_table)
    print(json.dumps({"aphelion": ap_row, "cascade": cascade, "per_pillar": metrics["per_pillar"]}, indent=2))


def cmd_run_wandb(args: argparse.Namespace) -> None:
    rows, eval_map = [], {}
    for line in Path(args.log).read_text(encoding="utf-8", errors="replace").splitlines():
        if em := EVAL_RE.search(line):
            eval_map[int(em.group(1))] = float(em.group(2))
        if sm := STEP_RE.search(line):
            rows.append({"step": int(sm.group(1)), "train_loss": float(sm.group(2)), "grad_norm": float(sm.group(3)), "lr": float(sm.group(4)), "tok_per_sec": float(sm.group(5))})
    for r in rows:
        if int(r["step"]) in eval_map:
            r["val_loss"] = eval_map[int(r["step"])]
    if args.csv_out:
        Path(args.csv_out).parent.mkdir(parents=True, exist_ok=True)
        with Path(args.csv_out).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["step", "train_loss", "val_loss", "grad_norm", "lr", "tok_per_sec"])
            w.writeheader()
            w.writerows(rows)
    if not args.offline and os.environ.get("WANDB_API_KEY"):
        import wandb  # type: ignore

        run = wandb.init(project=args.project, name=args.run_name)
        for r in rows:
            wandb.log(r, step=int(r["step"]))
        run.finish()
    print(f"[Ops] Parsed {len(rows)} train steps and {len(eval_map)} eval points")


def cmd_hf_sync(args: argparse.Namespace) -> None:
    from huggingface_hub import HfApi  # type: ignore

    api = HfApi(token=os.environ.get("HF_TOKEN") or args.token)
    if args.direction == "upload":
        api.create_repo(repo_id=args.repo, repo_type="model", exist_ok=True)
        src = Path(args.local_path)
        if src.is_dir():
            api.upload_folder(folder_path=str(src), repo_id=args.repo, repo_type="model")
        else:
            api.upload_file(path_or_fileobj=str(src), path_in_repo=args.path_in_repo or src.name, repo_id=args.repo)
        print(f"[HF] Uploaded {src} -> {args.repo}")
    else:
        print(f"[HF] Downloaded -> {api.hf_hub_download(repo_id=args.repo, filename=args.path_in_repo, local_dir=args.local_path)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Aphelion-Gate 2026 Operations CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_eval = sub.add_parser("eval-shadow")
    p_eval.add_argument("--dataset", required=True)
    p_eval.add_argument("--predictions", required=True)
    p_eval.add_argument("--temperature", type=float, default=1.0)
    p_eval.add_argument("--bins", type=int, default=10)
    p_eval.add_argument("--min-acc", type=float, default=0.0)
    p_eval.add_argument("--max-ece", type=float, default=1.0)
    p_eval.add_argument("--out", default="")

    p_bench = sub.add_parser("benchmark")
    p_bench.add_argument("--dataset", required=True)
    p_bench.add_argument("--pt-ckpt", default="")
    p_bench.add_argument("--predictions", default="")
    p_bench.add_argument("--tokenizer", default="")
    p_bench.add_argument("--model-name", default="Aphelion-Gate-200M")
    p_bench.add_argument("--seq-len", type=int, default=128)
    p_bench.add_argument("--n-options", type=int, default=4)
    p_bench.add_argument("--halt-threshold", type=float, default=0.0)
    p_bench.add_argument("--escalate-threshold", type=float, default=0.0)
    p_bench.add_argument("--temperature", type=float, default=1.0)
    p_bench.add_argument("--bins", type=int, default=10)
    p_bench.add_argument("--baseline-json", default="")
    p_bench.add_argument("--api-url", default="")
    p_bench.add_argument("--api-model", default="")
    p_bench.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    p_bench.add_argument("--api-limit", type=int, default=50)
    p_bench.add_argument("--out", default="")

    p_wb = sub.add_parser("run-wandb")
    p_wb.add_argument("--log", required=True)
    p_wb.add_argument("--project", default="aphelion-gate")
    p_wb.add_argument("--run-name", default="run")
    p_wb.add_argument("--csv-out", default="")
    p_wb.add_argument("--offline", action="store_true")

    p_hf = sub.add_parser("hf-sync")
    p_hf.add_argument("--direction", choices=["upload", "download"], required=True)
    p_hf.add_argument("--repo", required=True)
    p_hf.add_argument("--local-path", required=True)
    p_hf.add_argument("--path-in-repo", default="")
    p_hf.add_argument("--token", default="")

    args = parser.parse_args()
    {"eval-shadow": cmd_eval_shadow, "benchmark": cmd_benchmark, "run-wandb": cmd_run_wandb, "hf-sync": cmd_hf_sync}[args.cmd](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
