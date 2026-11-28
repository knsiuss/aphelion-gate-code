#!/usr/bin/env python3
"""Convert a JSONL router dataset into Aphelion .rbin binary shard format."""

import argparse
import json
import struct
from pathlib import Path

RBIN_MAGIC = 0x5242494E  # "RBIN"
RBIN_VERSION = 1


def convert_jsonl_to_rbin(
    input_path: Path,
    output_path: Path,
    seq_len: int | None = None,
    n_options: int | None = None,
    pad_id: int = 0,
) -> None:
    rows = []
    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    if not rows:
        raise ValueError(f"No records found in {input_path}")

    T = seq_len if seq_len is not None else len(rows[0]["tokens"])
    K = n_options if n_options is not None else len(rows[0]["opt_pos"])
    N = len(rows)

    header = struct.pack("<IIQII10I", RBIN_MAGIC, RBIN_VERSION, N, T, K, *([0] * 10))
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("wb") as out:
        out.write(header)
        for idx, row in enumerate(rows):
            decide_pos = int(row["decide_pos"])
            target = int(row["target"])
            opt_pos = [int(x) for x in row["opt_pos"]]
            tokens = [int(x) for x in row["tokens"]]

            if len(opt_pos) != K:
                raise ValueError(f"Row {idx}: expected {K} opt_pos, got {len(opt_pos)}")
            if len(tokens) < T:
                tokens = tokens + [pad_id] * (T - len(tokens))
            elif len(tokens) > T:
                tokens = tokens[:T]

            out.write(struct.pack(f"<ii{K}i{T}H", decide_pos, target, *opt_pos, *tokens))

    print(f"[jsonl_to_rbin] Wrote {N} samples (T={T}, K={K}) -> {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert JSONL router data to .rbin format")
    parser.add_argument("--input", "--in", "-i", type=Path, required=True, help="Input JSONL file")
    parser.add_argument("--output", "--out", "-o", type=Path, required=True, help="Output .rbin file")
    parser.add_argument("--seq-len", "-T", type=int, default=None, help="Sequence length T")
    parser.add_argument("--n-options", "--k", "-K", type=int, default=None, help="Number of options K")
    parser.add_argument("--max-vocab", type=int, default=None, help="Optional max vocab size (unused if tokens already in range)")
    parser.add_argument("--pad-id", type=int, default=0, help="Padding token ID")
    args = parser.parse_args()

    convert_jsonl_to_rbin(args.input, args.output, args.seq_len, args.n_options, args.pad_id)


if __name__ == "__main__":
    main()
