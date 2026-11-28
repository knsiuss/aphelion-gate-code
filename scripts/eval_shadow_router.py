#!/usr/bin/env python3
import argparse
import json
import math
from pathlib import Path


def softmax_temp(logits: list[float], temp: float) -> list[float]:
    inv_t = 1.0 / max(temp, 1e-6)
    scaled = [x * inv_t for x in logits]
    m = max(scaled)
    exps = [math.exp(x - m) for x in scaled]
    s = sum(exps)
    return [e / s for e in exps]


def evaluate_thresholds(records: list[dict], temp: float, thresholds: list[float]) -> None:
    n_total = len(records)
    if n_total == 0:
        raise ValueError("No records found for shadow evaluation")

    enriched = []
    for r in records:
        probs = softmax_temp(r["logits"], temp)
        pred = max(range(len(probs)), key=lambda i: probs[i])
        conf = probs[pred]
        tgt = int(r["target"])
        enriched.append((pred, conf, tgt, probs))

    base_correct = sum(1 for pred, _, tgt, _ in enriched if pred == tgt)
    print(f"[ShadowEval] N={n_total} | T={temp:.3f} | Unfiltered Acc={base_correct / n_total * 100:.2f}%")
    print("threshold | coverage | abstain_rate | gated_acc | false_exec_rate")
    print("-" * 68)

    for tau in thresholds:
        executed = [item for item in enriched if item[1] >= tau]
        n_exec = len(executed)
        cov = n_exec / n_total
        abstain = 1.0 - cov
        if n_exec > 0:
            exec_correct = sum(1 for pred, _, tgt, _ in executed if pred == tgt)
            gated_acc = exec_correct / n_exec
            false_exec = (n_exec - exec_correct) / n_total
        else:
            gated_acc = 0.0
            false_exec = 0.0
        print(
            f"   {tau:5.2f}  |  {cov*100:6.2f}% |   {abstain*100:6.2f}%   |  {gated_acc*100:6.2f}%  |     {false_exec*100:6.2f}%"
        )


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate router shadow-mode confidence thresholds")
    p.add_argument("--in", dest="inp", required=True, type=Path, help="JSONL with {'logits': [...], 'target': int}")
    p.add_argument("--temp", type=float, default=1.0, help="Calibration temperature T_opt")
    p.add_argument(
        "--thresholds",
        nargs="+",
        type=float,
        default=[0.50, 0.65, 0.75, 0.85, 0.90],
        help="Confidence thresholds tau to evaluate",
    )
    args = p.parse_args()

    records = []
    with args.inp.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    evaluate_thresholds(records, args.temp, args.thresholds)


if __name__ == "__main__":
    main()
