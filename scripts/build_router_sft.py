#!/usr/bin/env python3
"""Build large-scale .rbin router SFT train/val shards from xLAM + NO_TOOL negatives."""

import argparse
import json
import random
import struct
from pathlib import Path
from datasets import load_dataset
from tokenizers import Tokenizer

RBIN_MAGIC = 0x5242494E
RBIN_VERSION = 1


def pack_rbin(rows: list[dict], out_path: Path, seq_len: int, n_options: int, pad_id: int) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack("<IIQII10I", RBIN_MAGIC, RBIN_VERSION, len(rows), seq_len, n_options, *([0] * 10))
    with out_path.open("wb") as out:
        out.write(header)
        for row in rows:
            toks = row["tokens"][:seq_len]
            if len(toks) < seq_len:
                toks = toks + [pad_id] * (seq_len - len(toks))
            out.write(
                struct.pack(
                    f"<ii{n_options}i{seq_len}H",
                    row["decide_pos"],
                    row["target"],
                    *row["opt_pos"],
                    *toks,
                )
            )
    print(f"[build_router_sft] Wrote {len(rows)} samples (T={seq_len}, K={n_options}) -> {out_path}")


def format_tool(tool_obj: dict) -> str:
    name = str(tool_obj.get("name", "unknown"))
    desc = str(tool_obj.get("description", ""))[:120].replace("\n", " ")
    return f"{name}: {desc}"


def main() -> None:
    p = argparse.ArgumentParser(description="Build 30k-60k .rbin router SFT train/val shards")
    p.add_argument("--tokenizer-dir", type=Path, required=True, help="Dir with tokenizer.json & vocab_meta.json")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for router_train.rbin & router_val.rbin")
    p.add_argument("--max-samples", type=int, default=40000, help="Total samples to build (default: 40000)")
    p.add_argument("--seq-len", "-T", type=int, default=256, help="Sequence length T (default: 256)")
    p.add_argument("--k", "-K", type=int, default=4, help="Number of options K (default: 4)")
    p.add_argument("--val-ratio", type=float, default=0.1, help="Validation split ratio (default: 0.1)")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    args = p.parse_args()

    rng = random.Random(args.seed)
    tok = Tokenizer.from_file(str(args.tokenizer_dir / "tokenizer.json"))
    meta = json.loads((args.tokenizer_dir / "vocab_meta.json").read_text(encoding="utf-8"))
    sp = meta["special_tokens"]
    pad_id = int(sp["<|pad|>"])
    bos_id = int(sp["<|bos|>"])
    opt_id = int(sp["<|opt|>"])
    dec_id = int(sp["<|decide|>"])

    print("[build_router_sft] Streaming Salesforce/xlam-function-calling-60k ...")
    ds = load_dataset("Salesforce/xlam-function-calling-60k", split="train", streaming=True)

    raw_items = []
    tool_pool = []
    for row in ds:
        query = str(row.get("query", "")).strip()
        try:
            tools = json.loads(row["tools"]) if isinstance(row["tools"], str) else row["tools"]
            answers = json.loads(row["answers"]) if isinstance(row["answers"], str) else row["answers"]
        except Exception:
            continue
        if not query or not tools or not answers:
            continue
        gold_name = str(answers[0].get("name", ""))
        gold_tool = next((t for t in tools if str(t.get("name", "")) == gold_name), None)
        if gold_tool is None:
            continue
        for t in tools:
            tool_pool.append(format_tool(t))
        raw_items.append((query, format_tool(gold_tool), [format_tool(t) for t in tools if format_tool(t) != format_tool(gold_tool)]))
        if len(raw_items) >= args.max_samples:
            break

    print(f"[build_router_sft] Collected {len(raw_items)} valid items, encoding...")
    encoded_rows = []
    for query, gold_str, local_distractors in raw_items:
        cands = [gold_str]
        for d in local_distractors:
            if len(cands) >= args.k:
                break
            if d not in cands:
                cands.append(d)
        while len(cands) < args.k:
            d = rng.choice(tool_pool)
            if d not in cands:
                cands.append(d)

        order = list(range(args.k))
        rng.shuffle(order)
        shuffled = [cands[i] for i in order]
        target = order.index(0)

        toks = [bos_id] + tok.encode(f"User: {query}\nTools:\n").ids
        opt_pos = []
        for cand in shuffled:
            pos = len(toks)
            if pos >= args.seq_len - 2:
                break
            opt_pos.append(pos)
            toks.append(opt_id)
            toks.extend(tok.encode(cand + "\n").ids)

        if len(opt_pos) != args.k or len(toks) >= args.seq_len:
            continue

        decide_pos = len(toks)
        toks.append(dec_id)
        encoded_rows.append({
            "tokens": toks,
            "decide_pos": decide_pos,
            "opt_pos": opt_pos,
            "target": target,
        })

    rng.shuffle(encoded_rows)
    n_val = max(1, int(len(encoded_rows) * args.val_ratio))
    val_rows = encoded_rows[:n_val]
    train_rows = encoded_rows[n_val:]

    pack_rbin(train_rows, args.out_dir / "router_train.rbin", args.seq_len, args.k, pad_id)
    pack_rbin(val_rows, args.out_dir / "router_val.rbin", args.seq_len, args.k, pad_id)


if __name__ == "__main__":
    main()
