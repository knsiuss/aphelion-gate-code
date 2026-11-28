#!/usr/bin/env python3
"""Train a 32,768-vocab BPE tokenizer with 32 control tokens and pack a .bin shard."""

import argparse
import os
import struct
import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SHARD_MAGIC = 0x41504453  # "APDS"
SHARD_VERSION = 1
HEADER_BYTES = 1024
VOCAB_SIZE = 32768

CONTROL_TOKENS = [
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|unk|>",
    "<|state|>",
    "<|end_state|>",
    "<|question|>",
    "<|option|>",
    "<|opt_end|>",
    "<|decide|>",
    "<|tool_call|>",
    "<|tool_result|>",
    "<|abstain|>",
    "<|code|>",
    "<|end_code|>",
    "<|json|>",
] + [f"<|reserved_{i}|>" for i in range(16)]

assert len(CONTROL_TOKENS) == 32


def train_tokenizer(texts: list[str], save_path: str) -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=CONTROL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(texts, trainer=trainer)
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    tok.save(save_path)
    print(f"[OK] Saved tokenizer ({tok.get_vocab_size()} vocab) to {save_path}")
    return tok


def write_shard(path: str, tokens: np.ndarray, vocab_size: int) -> None:
    assert tokens.dtype == np.uint16
    num_tokens = int(tokens.size)
    header = struct.pack("<IIQI", SHARD_MAGIC, SHARD_VERSION, num_tokens, vocab_size)
    header += b"\x00" * (HEADER_BYTES - len(header))
    assert len(header) == HEADER_BYTES

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        f.write(header)
        f.write(tokens.tobytes())
    mb = os.path.getsize(path) / (1024 * 1024)
    print(f"[OK] Wrote {num_tokens:,} uint16 tokens ({mb:.2f} MiB) to {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="roneneldan/TinyStories")
    parser.add_argument("--split", default="train[:20000]")
    parser.add_argument("--tok-out", default="/tmp/aphelion_tok.json")
    parser.add_argument("--shard-out", default="/tmp/aphelion_real.bin")
    args = parser.parse_args()

    print(f"[INFO] Loading {args.dataset} ({args.split})...")
    ds = load_dataset(args.dataset, split=args.split)
    texts = [row["text"] for row in ds if row.get("text")]

    tok = train_tokenizer(texts, args.tok_out)
    eos_id = tok.token_to_id("<|eos|>")

    all_ids: list[int] = []
    for enc in tok.encode_batch(texts):
        all_ids.extend(enc.ids)
        all_ids.append(eos_id)

    arr = np.asarray(all_ids, dtype=np.uint16)
    write_shard(args.shard_out, arr, tok.get_vocab_size())


if __name__ == "__main__":
    main()