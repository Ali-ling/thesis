"""Audit the official KuaiRand-Pure logs and random-exposure intervention."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path


CHINA_TZ = timezone(timedelta(hours=8))
FEEDBACK_FIELDS = [
    "is_click",
    "is_like",
    "is_follow",
    "is_comment",
    "is_forward",
    "is_hate",
    "long_view",
    "is_profile_enter",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/kuairand/pure/extracted/KuaiRand-Pure/data"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/kuairand_pure_audit.json"),
    )
    return parser.parse_args()


def timestamp_text(value: int) -> str:
    return datetime.fromtimestamp(value / 1000, tz=CHINA_TZ).isoformat()


def audit_log(path: Path) -> dict[str, object]:
    users: set[int] = set()
    videos: set[int] = set()
    feedback_counts = {field: 0 for field in FEEDBACK_FIELDS}
    random_counts = Counter()
    date_counts = Counter()
    minimum_time = None
    maximum_time = None
    rows = 0
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        fields = list(reader.fieldnames or [])
        for row in reader:
            rows += 1
            users.add(int(row["user_id"]))
            videos.add(int(row["video_id"]))
            timestamp = int(row["time_ms"])
            minimum_time = (
                timestamp if minimum_time is None else min(minimum_time, timestamp)
            )
            maximum_time = (
                timestamp if maximum_time is None else max(maximum_time, timestamp)
            )
            random_counts[int(row["is_rand"])] += 1
            date_counts[str(row["date"])] += 1
            for field in FEEDBACK_FIELDS:
                feedback_counts[field] += int(row[field])
    if minimum_time is None or maximum_time is None:
        raise ValueError(f"empty log: {path}")
    return {
        "file": path.name,
        "rows": rows,
        "unique_users": len(users),
        "unique_videos": len(videos),
        "fields": fields,
        "time_range": {
            "min": timestamp_text(minimum_time),
            "max": timestamp_text(maximum_time),
        },
        "dates": {
            "first": min(date_counts),
            "last": max(date_counts),
            "count": len(date_counts),
            "rows_by_date": dict(sorted(date_counts.items())),
        },
        "is_rand_counts": {
            str(value): count for value, count in sorted(random_counts.items())
        },
        "feedback_counts": feedback_counts,
        "feedback_rates": {
            field: count / rows for field, count in feedback_counts.items()
        },
    }


def main() -> None:
    args = parse_args()
    logs = sorted(args.root.glob("log_*.csv"))
    if not logs:
        raise FileNotFoundError(args.root)
    audit = {path.name: audit_log(path) for path in logs}
    random_rows = sum(
        value["rows"] for value in audit.values() if value["file"].startswith("log_random")
    )
    standard_rows = sum(
        value["rows"]
        for value in audit.values()
        if value["file"].startswith("log_standard")
    )
    output = {
        "dataset": "Official KuaiRand-Pure",
        "source": "https://zenodo.org/records/10439422",
        "logs": audit,
        "random_rows": random_rows,
        "standard_rows": standard_rows,
        "random_to_standard_ratio": random_rows / max(standard_rows, 1),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
