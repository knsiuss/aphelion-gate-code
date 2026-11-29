#!/usr/bin/env python3
"""Stream aphelion_train / aphelion_train_router stdout to Weights & Biases live."""

import argparse
import os
import re
import subprocess
import sys
import wandb

RE_PRETRAIN = re.compile(
    r"\[step\s+(\d+)/\d+\]\s+loss=([0-9.]+)\s+gnorm=([0-9.]+)\s+lr=([0-9.eE+-]+)\s+tok/s=([0-9.]+)"
)
RE_EVAL = re.compile(r"\[EVAL step\s+(\d+)\]\s+val_loss=([0-9.]+)")
RE_ROUTER_STEP = re.compile(r"step\s+(\d+)/\d+\s+\|\s+train_loss=([0-9.]+)")
RE_VAL_CAL = re.compile(
    r"\[(Val Raw|Val Cal)\]\s+T=([0-9.]+)\s+\|\s+Acc=([0-9.]+)%\s+\|\s+NLL=([0-9.]+)\s+\|\s+Brier=([0-9.]+)\s+\|\s+ECE=([0-9.]+)"
)


def main() -> None:
    p = argparse.ArgumentParser(description="Run Aphelion binary and log metrics to W&B")
    p.add_argument("--project", default="aphelion-gate-200m", help="W&B project name")
    p.add_argument("--name", default=None, help="W&B run name")
    p.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to execute (after --)")
    args = p.parse_args()

    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        raise ValueError("Provide a command after --, e.g. python3 scripts/run_wandb.py -- ./build_bf16/aphelion_train ...")

    wandb.init(project=args.project, name=args.name, config={"cmd": " ".join(cmd)})

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    last_step = 0
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()

        m = RE_PRETRAIN.search(line)
        if m:
            step = int(m.group(1))
            last_step = step
            wandb.log({
                "train/loss": float(m.group(2)),
                "train/gnorm": float(m.group(3)),
                "train/lr": float(m.group(4)),
                "perf/tok_per_sec": float(m.group(5)),
            }, step=step)
            continue

        m = RE_EVAL.search(line)
        if m:
            step = int(m.group(1))
            last_step = max(last_step, step)
            wandb.log({"val/loss": float(m.group(2))}, step=step)
            continue

        m = RE_ROUTER_STEP.search(line)
        if m:
            step = int(m.group(1))
            last_step = step
            wandb.log({"router/train_loss": float(m.group(2))}, step=step)
            continue

        m = RE_VAL_CAL.search(line)
        if m:
            prefix = "val_raw" if m.group(1) == "Val Raw" else "val_cal"
            wandb.log({
                f"{prefix}/temperature": float(m.group(2)),
                f"{prefix}/acc_pct": float(m.group(3)),
                f"{prefix}/nll": float(m.group(4)),
                f"{prefix}/brier": float(m.group(5)),
                f"{prefix}/ece": float(m.group(6)),
            }, step=last_step)

    rc = proc.wait()
    wandb.finish(exit_code=rc)
    sys.exit(rc)


if __name__ == "__main__":
    main()
