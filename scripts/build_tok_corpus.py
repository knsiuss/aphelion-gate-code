#!/usr/bin/env python3
"""Stream-sample English web, code/schema, and tool-decision text for 32k BPE training."""

import argparse
import json
from pathlib import Path
from typing import TextIO

from datasets import load_dataset

# stack-edu publishes one config per language and has no `Json` config, so the
# schema slot comes from a real JSON-Schema corpus instead.
CODE_SOURCES = (
    ("HuggingFaceTB/stack-edu", "Python", "train", "CODE_PY"),
    ("HuggingFaceTB/stack-edu", "TypeScript", "train", "CODE_TS"),
    (
        "Emulated-Inc/json-schema-instances-training-pool",
        None,
        "train",
        "CODE_JSON_SCHEMA",
    ),
)

TOOL_SOURCES = (
    ("Team-ACE/ToolACE", None, "train", "TOOL_TOOLACE"),
    ("nvidia/When2Call", "test", "mcq", "TOOL_WHEN2CALL_MCQ"),
    ("nvidia/When2Call", "test", "llm_judge", "TOOL_WHEN2CALL_JUDGE"),
)

# Auto-approved gating: usable only after the account accepts the terms.
GATED_TOOL_SOURCES = (
    ("Salesforce/xlam-function-calling-60k", None, "train", "TOOL_XLAM"),
)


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

    A gated, renamed, or offline dataset should not throw away the samples the
    earlier sources already streamed into the same file.
    """
    try:
        return stream_take(dataset_name, config_name, split, limit, out_f, tag)
    except Exception as exc:  # noqa: BLE001 - per-source isolation is the point
        print(f"[Corpus][WARN] {tag} ({dataset_name}) skipped: {exc}")
        return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stream-sample English + code/schema + tool corpus for 32k tokenizer",
    )
    parser.add_argument("--out", required=True, type=Path, help="Output corpus .txt file")
    parser.add_argument(
        "--web-limit", type=int, default=20000,
        help="English web samples (fineweb-edu full, dclm half again)",
    )
    parser.add_argument(
        "--id-limit", type=int, default=0,
        help="Non-English/Indonesian samples (0 keeps the corpus English-focused)",
    )
    parser.add_argument("--code-limit", type=int, default=12000, help="Code & JSON/schema samples")
    parser.add_argument("--tool-limit", type=int, default=12000, help="Tool-calling & decision samples")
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
                args.web_limit, out_f, "WEB_EDU_EN",
            )
            total += take_or_warn(
                "mlfoundations/dclm-baseline-1.0", None, "train",
                args.web_limit // 2, out_f, "WEB_CONV_EN",
            )

        if args.id_limit > 0:
            total += take_or_warn(
                "epfml/FineWeb2-HQ", "ind_Latn", "train",
                args.id_limit, out_f, "WEB_ID",
            )

        if args.code_limit > 0:
            for index, (name, config, split, tag) in enumerate(CODE_SOURCES):
                total += take_or_warn(
                    name, config, split,
                    share_limit(args.code_limit, index, len(CODE_SOURCES)),
                    out_f, tag,
                )

        if args.tool_limit > 0:
            # When2Call `test` splits are benchmark data: drop these tagged
            # blocks before eval, or rely on 10-gram decontamination.
            tool_sources = (
                [*GATED_TOOL_SOURCES, *TOOL_SOURCES]
                if args.include_gated
                else list(TOOL_SOURCES)
            )
            for index, (name, config, split, tag) in enumerate(tool_sources):
                total += take_or_warn(
                    name, config, split,
                    share_limit(args.tool_limit, index, len(tool_sources)),
                    out_f, tag,
                )

    print(f"[Corpus] Done. Total samples written: {total} -> {args.out}")


if __name__ == "__main__":
    main()
