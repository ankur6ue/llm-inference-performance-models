#!/usr/bin/env python3
"""Download the pinned Gemma 4 E2B instruction checkpoint.

Use the configured Hugging Face cache, not the project directory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


MODEL_ID = "google/gemma-4-E2B-it"
MODEL_REVISION = "3e22461f65e89153144f8adb70e3b8c2cc9845a7"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID, help="Hugging Face model ID")
    parser.add_argument(
        "--revision",
        default=MODEL_REVISION,
        help="Immutable model revision to download",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=4,
        help="Maximum number of parallel download workers",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_workers < 1:
        raise ValueError("--max-workers must be at least 1")

    print(f"Downloading {args.model}@{args.revision} to the Hugging Face cache...")
    snapshot_path = Path(
        snapshot_download(
            repo_id=args.model,
            revision=args.revision,
            max_workers=args.max_workers,
        )
    )

    # stat() follows the cache symlinks, so this reports the actual snapshot
    # payload rather than the tiny size of the links themselves.
    total_bytes = sum(path.stat().st_size for path in snapshot_path.rglob("*") if path.is_file())
    print(f"Snapshot: {snapshot_path}")
    print(f"Files:    {sum(1 for path in snapshot_path.rglob('*') if path.is_file())}")
    print(f"Size:     {total_bytes / 1024**3:.2f} GiB")


if __name__ == "__main__":
    main()
