#!/usr/bin/env python3
"""Push/pull checkpoints and artifacts to a private Hugging Face model repo."""

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi


def resolve_token() -> str | None:
    """Return the hub write token, or None to fall back to a cached login.

    Colab Secrets can inject `HF_TOKEN`; locally, `HUGGINGFACE_HUB_TOKEN` or a
    previous `hf auth login` session works too.
    """
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")


def push_file(repo_id: str, local_path: Path, repo_path: str, token: str | None) -> None:
    """Upload one file, creating the private repo when it does not exist yet.

    Args:
        repo_id: Target model repo, e.g. `knsiuss/aphelion-gatecore-artifacts`.
        local_path: File on disk to upload.
        repo_path: Destination path inside the repo.
        token: Hub write token, or None to use the cached login.

    Raises:
        FileNotFoundError: If `local_path` is not a file.
    """
    if not local_path.is_file():
        raise FileNotFoundError(f"nothing to push: {local_path}")

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(local_path),
        path_in_repo=repo_path,
        repo_id=repo_id,
        repo_type="model",
    )
    print(f"[HF] Pushed {local_path} -> {repo_id}:{repo_path}")


def pull_file(repo_id: str, repo_path: str, local_path: Path, token: str | None) -> None:
    """Download one file from the repo to an exact local path.

    Args:
        repo_id: Source model repo.
        repo_path: Path of the file inside the repo.
        local_path: Exact destination path on disk.
        token: Hub read token, or None to use the cached login.
    """
    api = HfApi(token=token)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    downloaded = Path(
        api.hf_hub_download(
            repo_id=repo_id,
            filename=repo_path,
            repo_type="model",
            local_dir=str(local_path.parent),
        )
    )
    # hf_hub_download mirrors the repo layout under local_dir, so normalise it
    # back to the caller's path before reporting success.
    if downloaded != local_path:
        downloaded.replace(local_path)
    print(f"[HF] Pulled {repo_id}:{repo_path} -> {local_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sync GateCore artifacts/checkpoints with a private HF repo",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    push_cmd = sub.add_parser("push")
    push_cmd.add_argument("--repo", required=True)
    push_cmd.add_argument("--local", required=True, type=Path)
    push_cmd.add_argument("--remote", required=True)

    pull_cmd = sub.add_parser("pull")
    pull_cmd.add_argument("--repo", required=True)
    pull_cmd.add_argument("--remote", required=True)
    pull_cmd.add_argument("--local", required=True, type=Path)

    args = parser.parse_args()
    token = resolve_token()

    if args.cmd == "push":
        push_file(args.repo, args.local, args.remote, token)
    else:
        pull_file(args.repo, args.remote, args.local, token)


if __name__ == "__main__":
    main()
