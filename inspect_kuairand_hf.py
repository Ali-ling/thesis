"""Inspect the Hugging Face KuaiRand mirror metadata and files."""

from __future__ import annotations

import requests


BASE_URLS = [
    "https://hf-mirror.com",
    "https://huggingface.co",
]
DATASET = "salmon1802/KuaiRand"


def main() -> None:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 Chrome/124 Safari/537.36"
        )
    }
    payload = None
    for base in BASE_URLS:
        try:
            response = requests.get(
                f"{base}/api/datasets/{DATASET}",
                headers=headers,
                timeout=60,
            )
            response.raise_for_status()
            payload = response.json()
            print(f"metadata_source={base}")
            break
        except requests.RequestException as error:
            print(f"metadata_failed={base}: {error}")
    if payload is None:
        raise RuntimeError("could not read KuaiRand mirror metadata")
    print(f"id={payload.get('id')}")
    print(f"private={payload.get('private')}")
    print(f"license={payload.get('cardData', {}).get('license')}")
    print(f"downloads={payload.get('downloads')}")
    print(f"last_modified={payload.get('lastModified')}")
    siblings = payload.get("siblings", [])
    for item in siblings:
        print(f"file={item.get('rfilename')}")


if __name__ == "__main__":
    main()
