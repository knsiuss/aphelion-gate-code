#!/usr/bin/env python3
"""Dedup routing JSONL records and split them into train/val files."""

import argparse
import json
import random
import sys
from pathlib import Path

RecordKey = tuple[tuple[int, ...], tuple[int, ...], int]


def load_unique(path: Path) -> tuple[list[dict], int]:
    """Read records, keeping the first occurrence of each token layout.

    Returns:
        The de-duplicated records and how many non-empty lines were read.
    """
    rows: list[dict] = []
    seen: set[RecordKey] = set()
    read_count = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            read_count += 1
            record = json.loads(line)
            key: RecordKey = (
                tuple(record["tokens"]),
                tuple(record["opt_pos"]),
                int(record["decide_pos"]),
            )
            if key in seen:
                continue
            seen.add(key)
            rows.append(record)
    return rows, read_count


def split_rows(rows: list[dict], val_fraction: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Shuffle and split into (train, val), never starving train.

    Returns:
        Train rows and validation rows; with a single record, validation is empty.
    """
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    if not shuffled:
        return [], []

    val_size = max(1, int(len(shuffled) * val_fraction))
    val_size = min(val_size, len(shuffled) - 1)
    return shuffled[val_size:], shuffled[:val_size]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """Stream rows to `path`, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in rows:
            f.write(json.dumps(record) + "\n")


def push_to_hub(repo_id: str, prefix: str, locals_: tuple[Path, Path]) -> None:
    """Upload both splits through scripts/hf_sync.py."""
    # Works whether this file is run directly or imported from the repo root.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from hf_sync import push_file, resolve_token

    token = resolve_token()
    for local_path in locals_:
        remote_path = f"{prefix.strip('/')}/{local_path.name}"
        push_file(repo_id, local_path, remote_path, token)


def main() -> None:
    parser = argparse.ArgumentParser(description="Dedup and split routing JSONL into train/val")
    parser.add_argument("--in", "--input", "-i", dest="input", required=True, type=Path)
    parser.add_argument("--train-out", required=True, type=Path)
    parser.add_argument("--val-out", required=True, type=Path)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hf-repo", default=None, help="Hub repo id to upload both splits to")
    parser.add_argument("--hf-prefix", default="data/router", help="Repo path prefix for uploads")
    args = parser.parse_args()

    if not 0.0 < args.val_fraction < 1.0:
        parser.error("--val-fraction must be between 0 and 1")

    rows, read_count = load_unique(args.input)
    if not rows:
        raise SystemExit(f"[Split] no usable records in {args.input}")

    train_rows, val_rows = split_rows(rows, args.val_fraction, args.seed)
    write_jsonl(args.train_out, train_rows)
    write_jsonl(args.val_out, val_rows)

    print(
        f"[Split] Read={read_count} | Unique={len(rows)} | dropped={read_count - len(rows)} | "
        f"train={len(train_rows)} -> {args.train_out} | val={len(val_rows)} -> {args.val_out}"
    )

    if args.hf_repo:
        push_to_hub(args.hf_repo, args.hf_prefix, (args.train_out, args.val_out))


if __name__ == "__main__":
    main()
