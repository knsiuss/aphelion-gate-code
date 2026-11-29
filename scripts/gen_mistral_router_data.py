#!/usr/bin/env python3
"""Generate synthetic tool-routing & NO_TOOL hard-negative JSONL via Mistral API."""

import argparse
import json
import os
import random
import time
import urllib.request
from pathlib import Path

DOMAINS = [
    "weather and climate",
    "calendar and scheduling",
    "database SQL queries",
    "e-commerce orders and shipping",
    "file system and code search",
    "stock market and finance",
    "travel flights and hotels",
    "customer support tickets",
    "smart home IoT devices",
    "email and messaging",
]

PROMPT_TEMPLATE = """Generate {batch_size} diverse, realistic tool-routing examples for the domain "{domain}".
Return ONLY a valid JSON array of objects. Each object MUST have:
- "query": realistic user request (1-2 sentences)
- "options": array of exactly 4 short tool descriptions ("tool_name: description"), where ONE is "NO_TOOL: Answer directly using general knowledge without calling any external tool."
- "target": integer 0..3 indicating the single best option index. Include both tool-call cases and NO_TOOL hard-negative cases (where the query mentions domain keywords but does NOT need a tool).
"""


def call_mistral(api_key: str, model: str, prompt: str) -> list[dict]:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.8,
        "response_format": {"type": "json_object"},
    }).encode("utf-8")
    req = urllib.request.Request(
        "https://api.mistral.ai/v1/chat/completions",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"]["content"]
    parsed = json.loads(content)
    if isinstance(parsed, dict):
        for v in parsed.values():
            if isinstance(v, list):
                return v
        return []
    return parsed if isinstance(parsed, list) else []


def main() -> None:
    p = argparse.ArgumentParser(description="Generate synthetic router SFT data via Mistral API")
    p.add_argument("--out", type=Path, required=True, help="Output JSONL path")
    p.add_argument("--target-samples", type=int, default=1000, help="Total examples to generate")
    p.add_argument("--batch-size", type=int, default=10, help="Examples per API call")
    p.add_argument("--model", default="mistral-small-latest", help="Mistral model name")
    p.add_argument("--hf-repo", default="", help="Optional HF dataset repo ID to upload")
    args = p.parse_args()

    api_key = os.environ.get("MISTRAL_API_KEY", "").strip()
    if not api_key:
        try:
            from google.colab import userdata
            api_key = (userdata.get("MISTRAL_API_KEY") or "").strip()
            if not os.environ.get("HF_TOKEN"):
                hf_tok = userdata.get("HF_TOKEN")
                if hf_tok:
                    os.environ["HF_TOKEN"] = hf_tok.strip()
        except Exception:
            pass
    if not api_key:
        raise RuntimeError("Set MISTRAL_API_KEY in environment or Colab Secrets first.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    rng = random.Random(42)

    with args.out.open("a", encoding="utf-8") as f:
        while written < args.target_samples:
            domain = rng.choice(DOMAINS)
            prompt = PROMPT_TEMPLATE.format(batch_size=args.batch_size, domain=domain)
            try:
                items = call_mistral(api_key, args.model, prompt)
            except Exception as exc:
                print(f"[Mistral][WARN] {exc} — retrying in 3s...")
                time.sleep(3)
                continue

            for item in items:
                q = str(item.get("query", "")).strip()
                opts = item.get("options", [])
                tgt = item.get("target")
                if not q or not isinstance(opts, list) or len(opts) != 4 or tgt not in (0, 1, 2, 3):
                    continue
                f.write(json.dumps({"query": q, "options": opts, "target": int(tgt)}, ensure_ascii=False) + "\n")
                written += 1
                if written >= args.target_samples:
                    break
            f.flush()
            print(f"[Mistral] Generated {written}/{args.target_samples} samples...")

    print(f"[Mistral] Done -> {args.out}")

    if args.hf_repo:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(repo_id=args.hf_repo, repo_type="dataset", exist_ok=True)
        api.upload_file(
            path_or_fileobj=str(args.out),
            path_in_repo=args.out.name,
            repo_id=args.hf_repo,
            repo_type="dataset",
            commit_message=f"data: upload {written} synthetic router samples",
        )
        print(f"[HF] Uploaded {args.out} -> https://huggingface.co/datasets/{args.hf_repo}")


if __name__ == "__main__":
    main()
