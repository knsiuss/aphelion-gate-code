#!/usr/bin/env python3
"""Stream-sample diverse domain text into one flat corpus file for 32k BPE training."""

import argparse
import json
from pathlib import Path
from typing import TextIO

from datasets import load_dataset

# stack-edu publishes one config per language and has no `Json` config; JSON
# exposure comes from TypeScript/SQL/Shell plus the tool-call sources below.
CODE_CONFIGS = ("Python", "TypeScript", "SQL", "Shell")


def extract_text(row: dict) -> str:
    """Pull readable text out of one dataset row.

    Datasets disagree on shape (plain `text`, chat `messages`, `conversations`),
    so fall back to the raw JSON rather than dropping the sample.
    """
    for key in ("text", "content", "query", "prompt", "instruction", "conversations", "messages"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, list):
            parts = []
            for item in value:
                if isinstance(item, dict):
                    text = item.get("value") or item.get("content") or ""
                    if text:
                        parts.append(str(text))
                elif isinstance(item, str):
                    parts.append(item)
            if parts:
                return "\n".join(parts).strip()
    return json.dumps(row, ensure_ascii=False)


def share_limit(total: int, index: int, parts: int) -> int:
    """Split `total` across `parts` slots, front-loading the remainder by one."""
    base, remainder = divmod(max(total, 0), parts)
    return base + (1 if index < remainder else 0)


def stream_take(
    dataset_name: str,
    config_name: str | None,
    split: str,
    limit: int,
    out_f: TextIO,
    tag: str,
) -> int:
    """Stream up to `limit` rows from one dataset into `out_f`.

    Returns:
        Number of samples written.
    """
    if limit <= 0:
        return 0

    kwargs = {"split": split, "streaming": True}
    if config_name:
        dataset = load_dataset(dataset_name, config_name, **kwargs)
    else:
        dataset = load_dataset(dataset_name, **kwargs)

    count = 0
    for row in dataset:
        text = extract_text(row)
        if not text:
            continue
        out_f.write(f"\n### [{tag}]\n{text}\n")
        count += 1
        if count >= limit:
            break

    print(f"[Corpus] {tag} ({dataset_name}): {count} samples")
    return count


def take_or_warn(
    dataset_name: str,
    config_name: str | None,
    split: str,
    limit: int,
    out_f: TextIO,
    tag: str,
) -> int:
    """Run `stream_take`, downgrading a dead source to a warning.

    A renamed, gated, or offline dataset should not throw away the samples the
    earlier sources already streamed into the same file.
    """
    try:
        return stream_take(dataset_name, config_name, split, limit, out_f, tag)
    except Exception as exc:  # noqa: BLE001 - per-source isolation is the point
        print(f"[Corpus][WARN] {tag} ({dataset_name}) skipped: {exc}")
        return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stream-sample diverse domain texts for 32k tokenizer training",
    )
    parser.add_argument("--out", required=True, type=Path, help="Output corpus .txt file")
    parser.add_argument("--web-limit", type=int, default=15000)
    parser.add_argument("--id-limit", type=int, default=8000)
    parser.add_argument("--code-limit", type=int, default=10000)
    parser.add_argument("--tool-limit", type=int, default=8000)
    parser.add_argument(
        "--include-gated",
        action="store_true",
        help="Also sample gated datasets whose terms were accepted manually",
    )
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with args.out.open("w", encoding="utf-8") as out_f:
        if args.web_limit > 0:
            total += take_or_warn(
                "HuggingFaceFW/fineweb-edu", "sample-10BT", "train",
                args.web_limit, out_f, "WEB_EDU",
            )
            total += take_or_warn(
                "mlfoundations/dclm-baseline-1.0", None, "train",
                args.web_limit // 2, out_f, "WEB_CONV",
            )

        if args.id_limit > 0:
            total += take_or_warn(
                "epfml/FineWeb2-HQ", "ind_Latn", "train",
                args.id_limit, out_f, "WEB_ID",
            )

        if args.code_limit > 0:
            for index, config in enumerate(CODE_CONFIGS):
                total += take_or_warn(
                    "HuggingFaceTB/stack-edu", config, "train",
                    share_limit(args.code_limit, index, len(CODE_CONFIGS)),
                    out_f, f"CODE_{config.upper()}",
                )

        if args.tool_limit > 0:
            total += take_or_warn(
                "Team-ACE/ToolACE", None, "train",
                args.tool_limit // 2, out_f, "TOOL_TOOLACE",
            )
            total += take_or_warn(
                "nvidia/When2Call", None, "train_sft",
                args.tool_limit // 2, out_f, "TOOL_WHEN2CALL",
            )

        if args.include_gated:
            # Auto-approved gating: the account must have accepted the terms.
            # Salesforce/APIGen-MT-5k stays out even here; its licence bars
            # use by OpenAI competitors.
            total += take_or_warn(
                "Salesforce/xlam-function-calling-60k", None, "train",
                args.tool_limit // 2, out_f, "TOOL_XLAM",
            )

    print(f"[Corpus] Done. Total samples written: {total} -> {args.out}")


if __name__ == "__main__":
    main()
