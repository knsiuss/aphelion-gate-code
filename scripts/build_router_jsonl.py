#!/usr/bin/env python3
"""Build structured GateCore routing JSONL (prompt, K candidates, target index)."""

import argparse
import json
import random
import re
from pathlib import Path

from datasets import load_dataset
from tokenizers import Tokenizer

# Tool names are quoted JSON keys, and ToolACE names may contain spaces
# ("Market Trends API"), so capture everything up to the closing quote.
SYSTEM_TOOL_NAME = re.compile(r'"name"\s*:\s*"([^"]+)"')


def _parse_tool_name(item) -> str | None:
    if isinstance(item, dict):
        fn = item.get("function", item)
        name = fn.get("name")
        if name:
            return str(name)
        return json.dumps(fn, ensure_ascii=False)[:100]
    if isinstance(item, str) and item.strip():
        try:
            parsed = json.loads(item)
            if isinstance(parsed, dict):
                return _parse_tool_name(parsed)
        except Exception:
            pass
        return item.strip()[:100]
    return None


def _clean_tool_name(name: str | None) -> str | None:
    """Drop placeholder labels some datasets use for "no tool"."""
    if name is None:
        return None
    stripped = name.strip()
    if stripped.lower() in {"null", "none", "no_tool"}:
        return None
    return stripped


def _extract_gold_name(row: dict) -> str | None:
    # Explicit target columns win over free-form `answers`, which usually holds
    # a whole assistant turn (direct reply + tool call) instead of a tool name.
    for key in ("target_tool", "expected_tool", "tool_calls", "calls", "answers", "label"):
        raw = row.get(key)
        if raw is None:
            continue
        if isinstance(raw, str) and raw.strip():
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, list) and parsed:
                    return _clean_tool_name(_parse_tool_name(parsed[0]))
                if isinstance(parsed, dict):
                    return _clean_tool_name(_parse_tool_name(parsed))
            except Exception:
                return _clean_tool_name(raw)
        if isinstance(raw, list) and raw:
            return _clean_tool_name(_parse_tool_name(raw[0]))
        if isinstance(raw, dict):
            return _clean_tool_name(_parse_tool_name(raw))
    return None


def _extract_tool_names_from_system(system_text: str) -> list[str]:
    """Collect the function names listed in the system prompt.

    Returns:
        De-duplicated names in appearance order.
    """
    names: list[str] = []
    for match in SYSTEM_TOOL_NAME.finditer(system_text):
        name = match.group(1).strip()
        if name and len(name) <= 80 and name not in names:
            names.append(name)
    return names


def _extract_called_tool_from_assistant(asst_text: str, candidates_pool: list[str]) -> str | None:
    """Find which pool tool the assistant turn actually calls.

    Anchoring on known names keeps multi-word names intact and stops prose like
    "I cannot call get_weather" from being counted as a call.

    Returns:
        The earliest-mentioned pool name, or None for an abstention.
    """
    earliest: tuple[int, str] | None = None
    for name in candidates_pool:
        escaped = re.escape(name)
        for pattern in (rf"{escaped}\s*\(", rf'"name"\s*:\s*"{escaped}"'):
            match = re.search(pattern, asst_text)
            if match and (earliest is None or match.start() < earliest[0]):
                earliest = (match.start(), name)
    return earliest[1] if earliest else None


def _assemble_candidates(
    tool_names: list[str],
    gold_name: str | None,
    rng: random.Random,
    k_options: int,
) -> tuple[list[str], int]:
    """Pick K options (at least one tool slot plus abstain) and locate the gold one.

    Returns:
        The shuffled candidate list and the index of the gold option.
    """
    abstain_label = "no_tool"
    # Keep one slot for no_tool so the router can learn to refuse.
    max_tool_slots = max(1, k_options - 1)
    pool = list(tool_names)
    rng.shuffle(pool)
    selected = pool[:max_tool_slots]

    has_gold = bool(gold_name and gold_name in tool_names)
    if has_gold and gold_name not in selected:
        selected[-1] = gold_name

    candidates = list(selected)
    candidates.append(abstain_label)
    while len(candidates) < k_options:
        candidates.append(f"none_{len(candidates)}")
    candidates = candidates[:k_options]

    rng.shuffle(candidates)
    target_idx = candidates.index(gold_name) if has_gold else candidates.index(abstain_label)
    return candidates, target_idx


def _structured_row(
    row: dict,
    rng: random.Random,
    k_options: int,
) -> tuple[str, list[str], int] | None:
    """Handle {"prompt": str, "candidates": list[str], "target": int}."""
    if not ("prompt" in row and "candidates" in row and "target" in row):
        return None

    cands = [str(c) for c in row["candidates"]]
    target = int(row["target"])
    if len(cands) < 2 or not (0 <= target < len(cands)):
        return None

    indexed = list(enumerate(cands))
    rng.shuffle(indexed)
    picked = indexed[:k_options]
    if not any(orig == target for orig, _ in picked):
        picked[-1] = (target, cands[target])
    rng.shuffle(picked)

    gold_index = next(i for i, (orig, _) in enumerate(picked) if orig == target)
    candidates = [text for _, text in picked]
    # .rbin packing assumes a fixed K, so pad like the tool branches do.
    while len(candidates) < k_options:
        candidates.append(f"none_{len(candidates)}")
    return str(row["prompt"]).strip(), candidates, gold_index


def _toolace_row(
    row: dict,
    rng: random.Random,
    k_options: int,
) -> tuple[str, list[str], int] | None:
    """Handle {"system": str, "conversations": [{"from", "value"}, ...]} rows."""
    conversations = row.get("conversations")
    if not isinstance(conversations, list) or not conversations:
        return None

    user_query = None
    assistant_replies: list[str] = []
    for turn in conversations:
        if not isinstance(turn, dict):
            continue
        role = str(turn.get("from") or turn.get("role") or "").lower()
        value = str(turn.get("value") or turn.get("content") or "").strip()
        if not value:
            continue
        if role in ("user", "human") and user_query is None:
            user_query = value
        elif role in ("assistant", "gpt", "model"):
            assistant_replies.append(value)

    tool_names = _extract_tool_names_from_system(str(row.get("system") or ""))
    if not user_query or not tool_names:
        return None

    # ToolACE may split a call and its explanation across turns, so scan replies
    # in order instead of trusting only the first one.
    gold_name = None
    for reply in assistant_replies:
        gold_name = _extract_called_tool_from_assistant(reply, tool_names)
        if gold_name:
            break

    candidates, target_idx = _assemble_candidates(tool_names, gold_name, rng, k_options)
    return user_query, candidates, target_idx


def _tool_calling_row(
    row: dict,
    rng: random.Random,
    k_options: int,
) -> tuple[str, list[str], int] | None:
    """Handle generic {"query", "tools"} rows (xLAM shape)."""
    query = (
        row.get("query")
        or row.get("instruction")
        or row.get("prompt")
        or row.get("question")
    )
    tools_raw = row.get("tools") or row.get("apis") or row.get("functions")
    if not query or not tools_raw:
        return None

    tools = json.loads(tools_raw) if isinstance(tools_raw, str) else list(tools_raw)
    if not tools:
        return None

    tool_names: list[str] = []
    for tool in tools:
        name = _parse_tool_name(tool)
        if name and name not in tool_names:
            tool_names.append(name)
    if not tool_names:
        return None

    gold_name = _extract_gold_name(row)
    candidates, target_idx = _assemble_candidates(tool_names, gold_name, rng, k_options)
    return str(query).strip(), candidates, target_idx


def normalize_row(
    row: dict,
    rng: random.Random,
    k_options: int,
) -> tuple[str, list[str], int] | None:
    """Turn one dataset row into (prompt, K candidates, target index).

    Returns:
        None when the row cannot supply a prompt and at least two options.
    """
    return (
        _structured_row(row, rng, k_options)
        or _toolace_row(row, rng, k_options)
        or _tool_calling_row(row, rng, k_options)
    )


def encode_routing_record(
    tok: Tokenizer,
    prompt: str,
    candidates: list[str],
    target_idx: int,
    decide_id: int,
    opt_id: int,
    bos_id: int | None,
    eos_id: int | None,
    max_seq_len: int,
) -> dict | None:
    tokens: list[int] = []
    if bos_id is not None:
        tokens.append(int(bos_id))

    tokens.extend(tok.encode(f"Prompt:\n{prompt}\nCandidates:\n").ids)

    opt_pos: list[int] = []
    for idx, cand in enumerate(candidates):
        tokens.append(opt_id)
        opt_pos.append(len(tokens) - 1)
        tokens.extend(tok.encode(f"{idx}:{cand}\n").ids)

    tokens.extend(tok.encode("Router:").ids)
    tokens.append(decide_id)
    decide_pos = len(tokens) - 1

    if eos_id is not None:
        tokens.append(int(eos_id))

    if len(tokens) > max_seq_len:
        return None
    if len(opt_pos) != len(candidates) or not (0 <= decide_pos < len(tokens)):
        return None
    if not (0 <= target_idx < len(candidates)):
        return None

    return {
        "tokens": tokens,
        "decide_pos": decide_pos,
        "opt_pos": opt_pos,
        "target": int(target_idx),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build structured GateCore routing JSONL dataset")
    parser.add_argument("--dataset", required=True, help="HF dataset name or path to local .jsonl")
    parser.add_argument("--config", default=None, help="Optional HF dataset config name")
    parser.add_argument("--split", default="train", help="Dataset split")
    parser.add_argument("--tokenizer", required=True, type=Path, help="Path to tokenizer.json")
    parser.add_argument("--meta", required=True, type=Path, help="Path to vocab_meta.json")
    parser.add_argument("--out", required=True, type=Path, help="Output .jsonl path")
    parser.add_argument("--limit", type=int, default=5000, help="Max valid samples to write")
    parser.add_argument("--k", type=int, default=4, help="Number of routing options K")
    parser.add_argument("--max-seq-len", type=int, default=256, help="Max token sequence length T")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tok = Tokenizer.from_file(str(args.tokenizer))
    meta = json.loads(args.meta.read_text(encoding="utf-8"))
    specials = meta["special_tokens"]

    decide_id = int(specials["<|decide|>"])
    opt_id = int(specials["<|opt|>"])
    bos_id = specials.get("<|bos|>")
    eos_id = specials.get("<|eos|>")

    rng = random.Random(args.seed)

    local_path = Path(args.dataset)
    if args.dataset.endswith(".jsonl") and local_path.exists():
        def row_iter():
            with local_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        yield json.loads(line)
    else:
        dataset = (
            load_dataset(args.dataset, args.config, split=args.split, streaming=True)
            if args.config
            else load_dataset(args.dataset, split=args.split, streaming=True)
        )
        row_iter = lambda: iter(dataset)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    seen = 0
    written = 0
    target_counts = [0] * args.k

    with args.out.open("w", encoding="utf-8") as out_f:
        for row in row_iter():
            seen += 1
            norm = normalize_row(row, rng, args.k)
            if norm is None:
                continue
            prompt, candidates, target_idx = norm
            record = encode_routing_record(
                tok=tok,
                prompt=prompt,
                candidates=candidates,
                target_idx=target_idx,
                decide_id=decide_id,
                opt_id=opt_id,
                bos_id=int(bos_id) if bos_id is not None else None,
                eos_id=int(eos_id) if eos_id is not None else None,
                max_seq_len=args.max_seq_len,
            )
            if record is None:
                continue

            out_f.write(json.dumps(record) + "\n")
            written += 1
            target_counts[target_idx] += 1
            if written >= args.limit:
                break

    print(
        f"[RouterJSONL] Seen={seen} | Wrote={written} -> {args.out} | "
        f"target_hist={target_counts}"
    )


if __name__ == "__main__":
    main()
