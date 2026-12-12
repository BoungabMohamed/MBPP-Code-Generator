"""Download the trained model from the Hugging Face Hub into ./models/grpo-mbpp (or another folder).

Usage:  python scripts/download_model.py <username>/<repo-name> [--dest models/grpo-mbpp]
Private repos: log in first (`hf auth login`) or export HF_TOKEN. The token is never stored by this script.
"""
from __future__ import annotations

import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("repo_id", help="Hugging Face repo id, e.g. your-username/qwen2.5-coder-0.5b-grpo-mbpp")
    parser.add_argument("--dest", default="models/grpo-mbpp", help="target folder (default: models/grpo-mbpp)")
    args = parser.parse_args()

    from huggingface_hub import snapshot_download

    dest = Path(args.dest)
    dest = dest if dest.is_absolute() else PROJECT_ROOT / dest
    path = snapshot_download(
        repo_id=args.repo_id,
        local_dir=dest,
        ignore_patterns=["adapter/*", "assets/*"],  # the app needs only the merged model at the repo root
    )
    print(f"Model downloaded to: {path}")


if __name__ == "__main__":
    main()
