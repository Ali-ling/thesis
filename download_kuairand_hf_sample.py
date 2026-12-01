"""Download a small, paired KuaiRand audit sample from the HF mirror.

The default downloads only the first data block from each split.  Paired
user/item metadata can be requested once the data schema shows that it is
needed.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import snapshot_download


REPO_ID = "salmon1802/KuaiRand"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "valid", "test"],
        choices=["train", "valid", "test"],
    )
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument(
        "--include-metadata",
        action="store_true",
        help="Also download user_info and item_info for the selected block.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/kuairand/hf_sample"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.block < 0:
        raise ValueError("--block must be non-negative")

    patterns: list[str] = []
    for split in args.splits:
        patterns.append(f"{split}/data/part-{args.block:05d}.parquet")
        if args.include_metadata:
            patterns.extend(
                [
                    f"{split}/user_info/part-{args.block:05d}.parquet",
                    f"{split}/item_info/part-{args.block:05d}.parquet",
                ]
            )

    path = snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=args.output_dir,
        allow_patterns=patterns,
        endpoint=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"),
    )
    print(f"snapshot={path}")
    for pattern in patterns:
        file_path = Path(path) / pattern
        status = "ok" if file_path.is_file() else "missing"
        size = file_path.stat().st_size if file_path.is_file() else 0
        print(f"{status} {size:>12} {pattern}")


if __name__ == "__main__":
    main()
