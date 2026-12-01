"""Build a compact official KuaiRand-Pure intervention dataset.

Actions are the top primary video tags selected from the pre-intervention
standard log. Counts are stored separately for standard and randomly exposed
rows.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np


CHINA_TZ = timezone(timedelta(hours=8))
ACTIVE_GROUPS = {
    "high_active": 0,
    "full_active": 1,
    "middle_active": 2,
    "UNKNOWN": 3,
}
START_DATE = 20220408
END_DATE_EXCLUSIVE = 20220509
BLOCKS_PER_DAY = 48
BLOCK_COUNT = (END_DATE_EXCLUSIVE - START_DATE) * BLOCKS_PER_DAY


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/kuairand/pure/extracted/KuaiRand-Pure/data"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/kuairand/pure/application_v1"),
    )
    parser.add_argument("--top-actions", type=int, default=10)
    parser.add_argument("--top-tabs", type=int, default=3)
    return parser.parse_args()


def primary_tag(value: str) -> str:
    tokens = [token.strip() for token in value.split(",") if token.strip()]
    return tokens[0] if tokens else "0"


def load_video_tags(path: Path) -> dict[int, str]:
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        return {
            int(row["video_id"]): primary_tag(row["tag"])
            for row in reader
        }


def load_user_activity(path: Path) -> dict[int, str]:
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        return {
            int(row["user_id"]): row["user_active_degree"]
            for row in reader
        }


def block_index(date: int, hourmin: int) -> int:
    hour = int(hourmin) // 100
    minute = int(hourmin) % 100
    return (int(date) - START_DATE) * BLOCKS_PER_DAY + hour * 2 + minute // 30


def iter_log(path: Path):
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        yield from reader


def select_actions_and_tabs(
    path: Path,
    video_tags: dict[int, str],
    top_actions: int,
    top_tabs: int,
) -> tuple[list[str], list[int]]:
    tag_counts: Counter[str] = Counter()
    tab_counts: Counter[int] = Counter()
    for row in iter_log(path):
        tag_counts[video_tags.get(int(row["video_id"]), "0")] += 1
        tab_counts[int(row["tab"])] += 1
    actions = [
        tag for tag, _ in tag_counts.most_common(top_actions)
        if tag != "0"
    ]
    tabs = [tab for tab, _ in tab_counts.most_common(top_tabs)]
    return actions, tabs


def aggregate_log(
    path: Path,
    video_tags: dict[int, str],
    user_activity: dict[int, str],
    actions: list[str],
    tabs: list[int],
    action_offset: int,
    tab_offset: int,
    counts: np.ndarray,
    clicks: np.ndarray,
    long_views: np.ndarray,
) -> dict[str, object]:
    action_to_index = {tag: index for index, tag in enumerate(actions)}
    tab_to_index = {tab: index for index, tab in enumerate(tabs)}
    context_count = len(ACTIVE_GROUPS) * (len(tabs) + 1)
    action_count = len(actions) + 1
    other_action = action_offset + len(actions)
    rows = 0
    first_block = BLOCK_COUNT
    last_block = -1
    random_counts = Counter()
    for row in iter_log(path):
        block = block_index(int(row["date"]), int(row["hourmin"]))
        if not 0 <= block < BLOCK_COUNT:
            raise ValueError(f"block outside range: {block}")
        active_group = ACTIVE_GROUPS.get(
            user_activity.get(int(row["user_id"]), "UNKNOWN"),
            3,
        )
        tab_group = tab_to_index.get(int(row["tab"]), len(tabs))
        context = tab_offset + active_group * (len(tabs) + 1) + tab_group
        tag = video_tags.get(int(row["video_id"]), "0")
        action = action_offset + action_to_index.get(tag, other_action - action_offset)
        counts[block, context, action] += 1
        clicks[block, context, action] += int(row["is_click"])
        long_views[block, context, action] += int(row["long_view"])
        random_counts[int(row["is_rand"])] += 1
        first_block = min(first_block, block)
        last_block = max(last_block, block)
        rows += 1
    return {
        "file": path.name,
        "rows": rows,
        "first_block": first_block,
        "last_block": last_block,
        "is_rand_counts": {
            str(value): count for value, count in sorted(random_counts.items())
        },
        "context_count": context_count,
        "action_count": action_count,
    }


def main() -> None:
    args = parse_args()
    video_tags = load_video_tags(args.data_dir / "video_features_basic_pure.csv")
    user_activity = load_user_activity(args.data_dir / "user_features_pure.csv")
    pre_path = args.data_dir / "log_standard_4_08_to_4_21_pure.csv"
    actions, tabs = select_actions_and_tabs(
        pre_path,
        video_tags,
        args.top_actions,
        args.top_tabs,
    )
    context_count = len(ACTIVE_GROUPS) * (len(tabs) + 1)
    action_count = len(actions) + 1
    shape = (BLOCK_COUNT, context_count, action_count)
    standard_counts = np.zeros(shape, dtype=np.int64)
    standard_clicks = np.zeros(shape, dtype=np.int64)
    standard_long_views = np.zeros(shape, dtype=np.int64)
    random_counts = np.zeros(shape, dtype=np.int64)
    random_clicks = np.zeros(shape, dtype=np.int64)
    random_long_views = np.zeros(shape, dtype=np.int64)

    standard_files = [
        pre_path,
        args.data_dir / "log_standard_4_22_to_5_08_pure.csv",
    ]
    file_stats = []
    for path in standard_files:
        file_stats.append(
            aggregate_log(
                path,
                video_tags,
                user_activity,
                actions,
                tabs,
                0,
                0,
                standard_counts,
                standard_clicks,
                standard_long_views,
            )
        )
    random_path = args.data_dir / "log_random_4_22_to_5_08_pure.csv"
    file_stats.append(
        aggregate_log(
            random_path,
            video_tags,
            user_activity,
            actions,
            tabs,
            0,
            0,
            random_counts,
            random_clicks,
            random_long_views,
        )
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_dir / "aggregated.npz",
        standard_counts=standard_counts,
        standard_clicks=standard_clicks,
        standard_long_views=standard_long_views,
        random_counts=random_counts,
        random_clicks=random_clicks,
        random_long_views=random_long_views,
    )
    metadata = {
        "dataset": "Official KuaiRand-Pure",
        "source": "https://zenodo.org/records/10439422",
        "range_start": datetime(
            START_DATE // 10000,
            START_DATE % 10000 // 100,
            START_DATE % 100,
            tzinfo=CHINA_TZ,
        ).isoformat(),
        "range_end_exclusive": datetime(
            END_DATE_EXCLUSIVE // 10000,
            END_DATE_EXCLUSIVE % 10000 // 100,
            END_DATE_EXCLUSIVE % 100,
            tzinfo=CHINA_TZ,
        ).isoformat(),
        "block_minutes": 30,
        "block_count": BLOCK_COUNT,
        "top_tags": actions,
        "top_tabs": tabs,
        "context_count": context_count,
        "context_names": [
            f"{active}|tab_{tab}"
            for active in ACTIVE_GROUPS
            for tab in [*tabs, "other"]
        ],
        "action_count": action_count,
        "action_names": [f"tag_{tag}" for tag in actions] + ["other"],
        "reward_primary": "long_view",
        "reward_secondary": "is_click",
        "file_stats": file_stats,
        "standard_exposures": int(standard_counts.sum()),
        "random_exposures": int(random_counts.sum()),
        "standard_clicks": int(standard_clicks.sum()),
        "random_clicks": int(random_clicks.sum()),
        "standard_long_views": int(standard_long_views.sum()),
        "random_long_views": int(random_long_views.sum()),
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
