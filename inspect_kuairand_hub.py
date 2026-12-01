"""Inspect KuaiRand HF metadata using huggingface_hub."""

from __future__ import annotations

import os

from huggingface_hub import HfApi


def main() -> None:
    endpoint = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
    api = HfApi(endpoint=endpoint)
    info = api.dataset_info(
        "salmon1802/KuaiRand",
        files_metadata=True,
    )
    print(f"endpoint={endpoint}")
    print(f"id={info.id}")
    print(f"private={info.private}")
    print(f"last_modified={info.last_modified}")
    print(f"license={getattr(info.card_data, 'license', None)}")
    for sibling in sorted(info.siblings, key=lambda item: item.rfilename):
        print(f"{sibling.size or 0:>14} {sibling.rfilename}")


if __name__ == "__main__":
    main()
