"""Download metadata files for the processed Hugging Face KuaiRand dataset."""

from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import snapshot_download


def main() -> None:
    root = Path(__file__).resolve().parent / "data" / "kuairand" / "hf_metadata"
    path = snapshot_download(
        repo_id="salmon1802/KuaiRand",
        repo_type="dataset",
        local_dir=root,
        allow_patterns=["README.md", "meta_data.json", "block_manifest.json"],
        endpoint=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"),
    )
    print(f"snapshot={path}")
    for item in sorted(root.glob("*")):
        if item.is_file():
            print(f"{item.name} bytes={item.stat().st_size}")


if __name__ == "__main__":
    main()
