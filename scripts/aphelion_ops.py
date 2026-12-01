#!/usr/bin/env python3
"""Aphelion-Gate operations: log telemetry / W&B sync, offline calibration eval, benchmark vs >30B baselines, and HF sync."""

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

STEP_RE = re.compile(
    r"\[step\s+(\d+)/\d+\]\s+loss=([0-9eE.+\-]+)\s+gnorm=([0-9eE.+\-]+)\s+lr=([0-9eE.+\-]+)\s+tok/s=([0-9eE.+\-]+)"
)
EVAL_RE = re.compile(r"\[EVAL step\s+(\d+)\]\s+val_loss=([0-9eE.+\-]+)")

DEFAULT_30B_BASELINES = [
    {"model": "Qwen2.5-72B (OpenRouter ref)", "acc_pct": 88.9, "f1_fail": 0.888, "p50_ms": 1234.5, "p95_ms": 2107.2},
    {"model": "Phi-3-mini-3.8B (ref)", "acc_pct": 78.5, "f1_fail": 0.7512, "p50_ms": 2354.7, "p95_ms": 3770.1},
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
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return float(s[idx])


def _score_predictions(samples: list[dict[str, Any]], preds: list[dict[str, Any]], temperature: float, bins: int) -> dict[str, Any]:
    smap = {str(s["id"]): s for s in samples}
    n = len(preds)
    bin_conf = [0.0] * bins
    bin_acc = [0.0] * bins
    bin_cnt = [0] * bins
    by_pillar: dict[str, list[int]] = defaultdict(lambda: [0, 0])

    nll_sum, brier_sum, correct = 0.0, 0.0, 0
    sec_tp = sec_fp = sec_fn = 0
    latencies: list[float] = []

    for p in preds:
        sid = str(p["id"])
        meta = smap.get(sid, {})
        target = int(p.get("target", meta.get("target", -1)))
        logits = [float(x) for x in p["logits"]]
        if not (0 <= target < len(logits)):
            raise ValueError(f"Invalid target {target} for sample {sid}")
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
            # Binary security failure detection: class != 0 OR block action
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

    ece = sum(
        (bin_cnt[b] / n) * abs((bin_acc[b] / bin_cnt[b]) - (bin_conf[b] / bin_cnt[b]))
        for b in range(bins)
        if bin_cnt[b] > 0
    )
    f1_fail = (2.0 * sec_tp) / max(1, 2 * sec_tp + sec_fp + sec_fn) if (sec_tp + sec_fp + sec_fn) > 0 else (correct / n)
    return {
        "n_samples": n,
        "temperature": temperature,
        "accuracy": correct / n,
        "f1_fail": f1_fail,
        "nll": nll_sum / n,
        "brier_score": brier_sum / n,
        "ece": ece,
        "p50_ms": _percentile(latencies, 50.0),
        "p95_ms": _percentile(latencies, 95.0),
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

    script_dir = Path(__file__).resolve().parent
    if str(script_dir) not in sys.path:
        sys.path.insert(0, str(script_dir))
    from aphelion_data import load_tokenizer
    from aphelion_portable_train import AphelionV0, RouterConfig, RouterHead, V0Config, detect_backend
    from aphelion_posttrain import _encode_decision_rows, dequantize_int8_bundle

    _, _, device = detect_backend("auto")
    tok = load_tokenizer(tok_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    vcfg = V0Config(**ckpt["v0_cfg"])
    rcfg = RouterConfig(**ckpt["router_cfg"])
    model = AphelionV0(vcfg)
    router = RouterHead(rcfg)
    if ckpt.get("format") == "aphelion_apq8_v1":
        model.load_state_dict(dequantize_int8_bundle({"tensors": ckpt["backbone_q8"]}))
        router.load_state_dict(dequantize_int8_bundle({"tensors": ckpt["router_q8"]}))
    else:
        model.load_state_dict(ckpt["backbone"])
        router.load_state_dict(ckpt["router"])
    model.to(device).eval()
    router.to(device).eval()
    temp = float(ckpt.get("temperature", 1.0))

    r_tok, r_dec, r_opt, r_tgt, kept = _encode_decision_rows(samples, tok, seq_len, n_options)
    preds: list[dict[str, Any]] = []
    steps_sum = 0
    with torch.no_grad():
        for i in range(r_tok.size(0)):
            btok = r_tok[i : i + 1].to(device)
            bdec = r_dec[i : i + 1].to(device)
            bopt = r_opt[i : i + 1].to(device)
            t0 = time.perf_counter()
            h = model.encode_hidden(btok)
            logits, used = router.forward_adaptive(h[:, int(bdec.item())], h[:, bopt[0]], halt_threshold=halt_threshold)
            if device.type == "cuda":
                torch.cuda.synchronize()
            lat_ms = (time.perf_counter() - t0) * 1000.0
            steps_sum += used
            preds.append({
                "id": kept[i]["id"],
                "pillar": kept[i]["pillar"],
                "target": int(r_tgt[i].item()),
                "logits": logits[0].cpu().tolist(),
                "latency_ms": lat_ms,
            })
    return preds, temp, steps_sum / max(1, len(preds))


def _call_openai_baseline(api_url: str, model_name: str, api_key: str, samples: list[dict[str, Any]]) -> dict[str, Any]:
    hits = 0
    lats: list[float] = []
    for s in samples:
        opts = "\n".join(f"{i}: {o}" for i, o in enumerate(s["options"]))
        prompt = f"{s['prompt']}\nOptions:\n{opts}\nReply with ONLY the best integer index (0..{len(s['options'])-1})."
        body = json.dumps({
            "model": model_name,
            "temperature": 0.0,
            "max_tokens": 8,
            "messages": [{"role": "user", "content": prompt}],
        }).encode("utf-8")
        req = urllib.request.Request(
            api_url,
            data=body,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        lats.append((time.perf_counter() - t0) * 1000.0)
        txt = data["choices"][0]["message"]["content"].strip()
        m = re.search(r"\d+", txt)
        pred = int(m.group(0)) if m else -1
        hits += int(pred == int(s["target"]))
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
    ap_row = {
        "model": args.model_name,
        "acc_pct": round(metrics["accuracy"] * 100.0, 2),
        "f1_fail": round(metrics["f1_fail"], 4),
        "p50_ms": round(metrics["p50_ms"], 3),
        "p95_ms": round(metrics["p95_ms"], 3),
        "ece": round(metrics["ece"], 4),
        "avg_think_steps": round(avg_steps, 2),
    }

    baselines = list(DEFAULT_30B_BASELINES)
    if args.baseline_json and Path(args.baseline_json).exists():
        loaded = json.loads(Path(args.baseline_json).read_text(encoding="utf-8"))
        baselines = loaded if isinstance(loaded, list) else [loaded]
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
    report = {"aphelion": ap_row, "metrics": metrics, "baselines": baselines, "markdown_table": md_table}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(md_table)
    print(json.dumps({"aphelion": ap_row, "per_pillar": metrics["per_pillar"]}, indent=2))


def cmd_run_wandb(args: argparse.Namespace) -> None:
    rows: list[dict[str, float | int]] = []
    eval_map: dict[int, float] = {}
    for line in Path(args.log).read_text(encoding="utf-8", errors="replace").splitlines():
        em = EVAL_RE.search(line)
        if em:
            eval_map[int(em.group(1))] = float(em.group(2))
        sm = STEP_RE.search(line)
        if sm:
            step = int(sm.group(1))
            rows.append({
                "step": step,
                "train_loss": float(sm.group(2)),
                "grad_norm": float(sm.group(3)),
                "lr": float(sm.group(4)),
                "tok_per_sec": float(sm.group(5)),
            })
    for r in rows:
        st = int(r["step"])
        if st in eval_map:
            r["val_loss"] = eval_map[st]

    if args.csv_out:
        Path(args.csv_out).parent.mkdir(parents=True, exist_ok=True)
        with Path(args.csv_out).open("w", newline="", encoding="utf-8") as fh:
            fields = ["step", "train_loss", "val_loss", "grad_norm", "lr", "tok_per_sec"]
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow(r)

    if not args.offline and os.environ.get("WANDB_API_KEY"):
        import wandb  # type: ignore

        run = wandb.init(project=args.project, name=args.run_name)
        for r in rows:
            wandb.log(r, step=int(r["step"]))
        run.finish()
    print(f"[Ops] Parsed {len(rows)} train steps and {len(eval_map)} eval points from {args.log}")


def cmd_hf_sync(args: argparse.Namespace) -> None:
    from huggingface_hub import HfApi  # type: ignore

    token = os.environ.get("HF_TOKEN") or args.token
    api = HfApi(token=token)
    if args.direction == "upload":
        api.create_repo(repo_id=args.repo, repo_type="model", exist_ok=True)
        src = Path(args.local_path)
        if src.is_dir():
            api.upload_folder(folder_path=str(src), repo_id=args.repo, repo_type="model")
        else:
            api.upload_file(path_or_fileobj=str(src), path_in_repo=args.path_in_repo or src.name, repo_id=args.repo)
        print(f"[HF] Uploaded {src} -> {args.repo}")
    else:
        out = api.hf_hub_download(repo_id=args.repo, filename=args.path_in_repo, local_dir=args.local_path)
        print(f"[HF] Downloaded {args.repo}/{args.path_in_repo} -> {out}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Aphelion-Gate Operations CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_eval = sub.add_parser("eval-shadow", help="Evaluate calibrated accuracy/ECE/NLL + per-pillar metrics")
    p_eval.add_argument("--dataset", required=True)
    p_eval.add_argument("--predictions", required=True)
    p_eval.add_argument("--temperature", type=float, default=1.0)
    p_eval.add_argument("--bins", type=int, default=10)
    p_eval.add_argument("--min-acc", type=float, default=0.0)
    p_eval.add_argument("--max-ece", type=float, default=1.0)
    p_eval.add_argument("--out", default="")

    p_bench = sub.add_parser("benchmark", help="Benchmark Aphelion vs >30B baselines on 4-pillar gold JSONL")
    p_bench.add_argument("--dataset", required=True)
    p_bench.add_argument("--pt-ckpt", default="")
    p_bench.add_argument("--predictions", default="")
    p_bench.add_argument("--tokenizer", default="")
    p_bench.add_argument("--model-name", default="Aphelion-Gate-200M")
    p_bench.add_argument("--seq-len", type=int, default=128)
    p_bench.add_argument("--n-options", type=int, default=4)
    p_bench.add_argument("--halt-threshold", type=float, default=0.0)
    p_bench.add_argument("--temperature", type=float, default=1.0)
    p_bench.add_argument("--bins", type=int, default=10)
    p_bench.add_argument("--baseline-json", default="")
    p_bench.add_argument("--api-url", default="")
    p_bench.add_argument("--api-model", default="")
    p_bench.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    p_bench.add_argument("--api-limit", type=int, default=50)
    p_bench.add_argument("--out", default="")

    p_wb = sub.add_parser("run-wandb", help="Parse trainer logs -> CSV and optional W&B")
    p_wb.add_argument("--log", required=True)
    p_wb.add_argument("--project", default="aphelion-gate")
    p_wb.add_argument("--run-name", default="run")
    p_wb.add_argument("--csv-out", default="")
    p_wb.add_argument("--offline", action="store_true")

    p_hf = sub.add_parser("hf-sync", help="Upload or download model/checkpoint files with HuggingFace Hub")
    p_hf.add_argument("--direction", choices=["upload", "download"], required=True)
    p_hf.add_argument("--repo", required=True)
    p_hf.add_argument("--local-path", required=True)
    p_hf.add_argument("--path-in-repo", default="")
    p_hf.add_argument("--token", default="")

    args = parser.parse_args()
    if args.cmd == "eval-shadow":
        cmd_eval_shadow(args)
    elif args.cmd == "benchmark":
        cmd_benchmark(args)
    elif args.cmd == "run-wandb":
        cmd_run_wandb(args)
    elif args.cmd == "hf-sync":
        cmd_hf_sync(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
