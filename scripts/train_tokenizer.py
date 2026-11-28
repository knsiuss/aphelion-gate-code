#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

SPECIAL_TOKENS = [
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|decide|>",
    "<|opt|>",
]


def train_vocab(corpus_paths: list[Path], out_dir: Path, vocab_size: int) -> None:
    if vocab_size > 65535:
        raise ValueError("vocab_size must be <= 65535 for uint16 .rbin storage")

    out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer(BPE(unk_token="<|pad|>"))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
    )
    files = [str(p) for p in corpus_paths]
    tok.train(files, trainer)

    tok_path = out_dir / "tokenizer.json"
    tok.save(str(tok_path))

    special_map = {name: tok.token_to_id(name) for name in SPECIAL_TOKENS}
    meta = {
        "vocab_size": tok.get_vocab_size(),
        "special_tokens": special_map,
    }
    (out_dir / "vocab_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[Tokenizer] Saved {tok_path} (vocab_size={meta['vocab_size']})")
    print("[Tokenizer] Special token IDs:", json.dumps(special_map))


def main() -> None:
    p = argparse.ArgumentParser(description="Train fixed 32k BPE tokenizer with router special tokens")
    p.add_argument("--corpus", nargs="+", required=True, type=Path, help="Training text/JSONL files")
    p.add_argument("--out", required=True, type=Path, help="Output directory (e.g. artifacts/tokenizer_32k)")
    p.add_argument("--vocab-size", type=int, default=32768, help="Target vocab size (default: 32768)")
    args = p.parse_args()
    train_vocab(args.corpus, args.out, args.vocab_size)


if __name__ == "__main__":
    main()
