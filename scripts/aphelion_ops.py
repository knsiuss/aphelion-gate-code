#!/usr/bin/env python3
"""Aphelion-Gate operations: log telemetry / W&B sync, offline calibration eval, and HuggingFace Hub sync."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

STEP_RE = re.compile(
    r"\[step\s+(\d+)/\d+\]\s+loss=([0-9eE.+\-]+)\s+gnorm=([0-9eE.+\-]+)\s+lr=([0-9eE.+\-]+)\s+tok/s=([0-9eE.+\-]+)"
)
EVAL_RE = re.compile(r"\[EVAL step\s+(\d+)\]\s+val_loss=([0-9eE.+\-]+)")


def _softmax(logits: list[float], temp: float) -> list[float]:
    inv_t = 1.0 / temp
    m = max(x * inv_t for x in logits)
    exps = [math.exp(x * inv_t - m) for x in logits]
    s = sum(exps)
    return [e / s for e in exps]


def cmd_eval_shadow(args: argparse.Namespace) -> None:
    """Compute exact Accuracy, NLL, Brier, ECE, and per-pillar breakdown."""
    samples = {}
    for line in Path(args.dataset).read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            samples[str(obj["id"])] = obj

    preds = []
    for line in Path(args.predictions).read_text(encoding="utf-8").splitlines():
        if line.strip():
            preds.append(json.loads(line))
    if not preds:
        raise RuntimeError("No predictions found")

    n = len(preds)
    n_bins = args.bins
    bin_conf = [0.0] * n_bins
    bin_acc = [0.0] * n_bins
    bin_cnt = [0] * n_bins
    by_pillar: dict[str, list[int]] = defaultdict(lambda: [0, 0])

    nll_sum = 0.0
    brier_sum = 0.0
    correct = 0

    for p in preds:
        sid = str(p["id"])
        meta = samples.get(sid, {})
        target = int(p.get("target", meta.get("target", -1)))
        logits = [float(x) for x in p["logits"]]
        if not (0 <= target < len(logits)):
            raise ValueError(f"Invalid target {target} for sample {sid}")
        probs = _softmax(logits, args.temperature)
        pred_cls = max(range(len(probs)), key=lambda i: probs[i])
        conf = probs[pred_cls]
        hit = int(pred_cls == target)
        correct += hit
        nll_sum -= math.log(max(probs[target], 1e-12))
        brier_sum += sum((probs[k] - (1.0 if k == target else 0.0)) ** 2 for k in range(len(probs)))

        b = min(n_bins - 1, max(0, int(conf * n_bins)))
        bin_conf[b] += conf
        bin_acc[b] += hit
        bin_cnt[b] += 1

        pillar = str(meta.get("pillar", p.get("pillar", "unknown")))
        by_pillar[pillar][0] += hit
        by_pillar[pillar][1] += 1

    ece = 0.0
    for b in range(n_bins):
        if bin_cnt[b] > 0:
            ece += (bin_cnt[b] / n) * abs((bin_acc[b] / bin_cnt[b]) - (bin_conf[b] / bin_cnt[b]))

    report = {
        "n_samples": n,
        "temperature": args.temperature,
        "accuracy": correct / n,
        "nll": nll_sum / n,
        "brier_score": brier_sum / n,
        "ece": ece,
        "per_pillar": {k: {"accuracy": h / c, "correct": h, "count": c} for k, (h, c) in sorted(by_pillar.items())},
        "passed": (correct / n) >= args.min_acc and ece <= args.max_ece,
    }
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        sys.exit(2)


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
    elif args.cmd == "run-wandb":
        cmd_run_wandb(args)
    elif args.cmd == "hf-sync":
        cmd_hf_sync(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
