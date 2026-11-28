#!/usr/bin/env python3
import argparse
import json
import struct
from pathlib import Path

MAGIC = 0x5242494E  # "RBIN"
VERSION = 1


def clamp_pos(pos: int, max_len: int, name: str, idx: int, warns: list[str]) -> int:
    if pos < 0:
        warns.append(f"sample {idx}: {name}={pos} < 0, clamped to 0")
        return 0
    if pos >= max_len:
        warns.append(f"sample {idx}: {name}={pos} >= {max_len}, clamped to {max_len - 1}")
        return max_len - 1
    return pos


def convert(inp: Path, out: Path, seq_len: int, n_options: int, pad_id: int, max_vocab: int) -> None:
    if max_vocab > 65535:
        raise ValueError("max_vocab cannot exceed 65535 because .rbin stores tokens as uint16")

    records: list[tuple[int, int, list[int], list[int]]] = []
    warns: list[str] = []

    with inp.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f):
            line = raw.strip()
            if not line:
                continue
            obj = json.loads(line)
            toks_raw = obj["tokens"]
            opt_raw = obj["opt_pos"]
            target = int(obj["target"])
            decide_pos = int(obj["decide_pos"])

            if len(opt_raw) != n_options:
                raise ValueError(f"line {line_no + 1}: len(opt_pos)={len(opt_raw)} != --k {n_options}")
            if not (0 <= target < n_options):
                raise ValueError(f"line {line_no + 1}: target={target} out of range [0, {n_options})")

            for t in toks_raw:
                if t < 0 or t >= max_vocab:
                    raise ValueError(f"line {line_no + 1}: token id {t} out of range [0, {max_vocab})")

            # Potong atau pad token ke seq_len (T)
            if len(toks_raw) >= seq_len:
                toks = [int(x) for x in toks_raw[:seq_len]]
                eff_len = seq_len
            else:
                toks = [int(x) for x in toks_raw] + [pad_id] * (seq_len - len(toks_raw))
                eff_len = len(toks_raw)

            c_decide = clamp_pos(decide_pos, eff_len, "decide_pos", line_no + 1, warns)
            c_opts = [
                clamp_pos(int(p), eff_len, f"opt_pos[{k}]", line_no + 1, warns)
                for k, p in enumerate(opt_raw)
            ]
            records.append((c_decide, target, c_opts, toks))

    if not records:
        raise ValueError(f"No valid records found in {inp}")

    out.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack("<IIQII10I", MAGIC, VERSION, len(records), seq_len, n_options, *([0] * 10))
    opt_fmt = f"<{n_options}i"
    tok_fmt = f"<{seq_len}H"

    with out.open("wb") as w:
        w.write(header)
        for decide_pos, target, opt_pos, toks in records:
            w.write(struct.pack("<ii", decide_pos, target))
            w.write(struct.pack(opt_fmt, *opt_pos))
            w.write(struct.pack(tok_fmt, *toks))

    print(f"[jsonl_to_rbin] Wrote {len(records)} samples (T={seq_len}, K={n_options}) -> {out}")
    for msg in warns[:10]:
        print(f"  WARN: {msg}")
    if len(warns) > 10:
        print(f"  WARN: ... {len(warns) - 10} more warnings")


def main() -> None:
    p = argparse.ArgumentParser(description="Convert routing JSONL dataset to GateCore .rbin shard")
    p.add_argument("--in", dest="inp", required=True, type=Path, help="Input .jsonl path")
    p.add_argument("--out", dest="out", required=True, type=Path, help="Output .rbin path")
    p.add_argument("--seq-len", type=int, required=True, help="Fixed sequence length T")
    p.add_argument("--k", type=int, required=True, help="Number of routing options K")
    p.add_argument("--pad-id", type=int, default=0, help="Pad token ID (default: 0)")
    p.add_argument("--max-vocab", type=int, default=32768, help="Max allowed token ID / vocab size (<= 65535)")
    args = p.parse_args()
    convert(args.inp, args.out, args.seq_len, args.k, args.pad_id, args.max_vocab)


if __name__ == "__main__":
    main()