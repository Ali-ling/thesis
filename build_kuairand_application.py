"""Build a compact logged-bandit application table from KuaiRand HF samples.

Contexts are deterministic user strata and actions are primary video tags. The
script stores exposure, click, and long-view counts in 30-minute blocks. It does
not estimate policy values because the processed mirror contains no logged
propensity scores.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from audit_kuairand_hf_sample import load_item_categories, load_user_sequences


DEFAULT_SPLITS = ("train", "valid", "test")
BLOCK_MINUTES = 30
BLOCK_MS = BLOCK_MINUTES * 60 * 1000
DAY_MS = 24 * 60 * 60 * 1000
CHINA_TZ = timezone(timedelta(hours=8))
RANGE_START_LOCAL = datetime(2022, 4, 7, 0, 0, 0, tzinfo=CHINA_TZ)
RANGE_END_LOCAL = datetime(2022, 5, 9, 0, 0, 0, tzinfo=CHINA_TZ)
START_MS = int(RANGE_START_LOCAL.replace(tzinfo=timezone.utc).timestamp() * 1000)
BLOCK_COUNT = int(
    (RANGE_END_LOCAL - RANGE_START_LOCAL).total_seconds() * 1000 / BLOCK_MS
)

ACTIVITY_GROUPS = {
    2: 0,
    3: 0,
    5: 0,
    8: 0,
    10: 0,
    6: 1,
    7: 2,
    9: 2,
}
ACTIVITY_NAMES = ("low_or_rare", "active_6", "high_7_or_9")
TAB_GROUPS = {1: 0, 2: 1, 5: 2}
TAB_NAMES = ("tab_1", "tab_2", "tab_5", "tab_other")

V2_ACTIVITY_GROUPS = {6: 0, 7: 1, 9: 1}
V2_ACTIVITY_NAMES = ("active_6", "high_7_or_9")
V2_TAB_GROUPS = {1: 0, 2: 1, 5: 2}
V2_TAB_NAMES = ("tab_1", "tab_2", "tab_5")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/kuairand/hf_sample"),
    )
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=250_000)
    parser.add_argument("--top-actions", type=int, default=10)
    parser.add_argument(
        "--context-design",
        choices=["v1", "v2"],
        default="v1",
        help=(
            "v1 keeps all activity/tab strata; v2 keeps only the six "
            "high-support major strata."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/kuairand/application_v1"),
    )
    return parser.parse_args()


def split_paths(root: Path, split: str, block: int) -> tuple[Path, Path, Path]:
    return (
        root / split / "data" / f"part-{block:05d}.parquet",
        root / split / "user_info" / f"part-{block:05d}.parquet",
        root / split / "item_info" / f"part-{block:05d}.parquet",
    )


def iter_joined(
    data_path: Path,
    users: dict[str, Any],
    items: dict[str, Any],
    batch_size: int,
):
    parquet = pq.ParquetFile(data_path)
    columns = [
        "user_index",
        "item_index",
        "seq_len",
        "user_active_degree",
        "tab",
        "is_click",
        "long_view",
    ]
    category_lookup = items["categories"]["primary_tag"]
    for batch in parquet.iter_batches(batch_size=batch_size, columns=columns):
        user_index = batch.column("user_index").to_numpy(zero_copy_only=False)
        item_index = batch.column("item_index").to_numpy(zero_copy_only=False)
        seq_len = batch.column("seq_len").to_numpy(zero_copy_only=False).astype(np.int64)
        lengths = users["length_by_user"][user_index]
        if np.any(seq_len >= lengths):
            raise ValueError("sequence index outside user history")
        flat_index = users["offset_by_user"][user_index] + seq_len
        yield {
            "timestamp_ms": users["flat_timestamp"][flat_index],
            "primary_tag": category_lookup[item_index].astype(np.int64),
            "user_active_degree": (
                batch.column("user_active_degree")
                .to_numpy(zero_copy_only=False)
                .astype(np.int64)
            ),
            "tab": batch.column("tab").to_numpy(zero_copy_only=False).astype(np.int64),
            "click": batch.column("is_click").to_numpy(zero_copy_only=False),
            "long_view": batch.column("long_view").to_numpy(zero_copy_only=False),
        }


def context_index(
    active_degree: np.ndarray,
    tab: np.ndarray,
    activity_groups: dict[int, int],
    tab_groups: dict[int, int],
    tab_count: int,
) -> np.ndarray:
    activity_group = np.full(active_degree.shape, -1, dtype=np.int64)
    for value, group in activity_groups.items():
        activity_group[active_degree == value] = group
    tab_group = np.full(tab.shape, -1, dtype=np.int64)
    for value, group in tab_groups.items():
        tab_group[tab == value] = group
    context = activity_group * tab_count + tab_group
    context[(activity_group < 0) | (tab_group < 0)] = -1
    return context


def rank_top_tags(
    root: Path,
    split: str,
    block: int,
    batch_size: int,
    activity_groups: dict[int, int] | None = None,
    tab_groups: dict[int, int] | None = None,
    tab_count: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    print("selecting_actions_from_split=train", flush=True)
    data_path, user_path, item_path = split_paths(root, split, block)
    users = load_user_sequences(user_path)
    items = load_item_categories(item_path)
    maximum = int(items["categories"]["primary_tag"].max())
    counts = np.zeros(maximum + 1, dtype=np.int64)
    for chunk in iter_joined(data_path, users, items, batch_size):
        primary_tag = chunk["primary_tag"]
        if activity_groups is not None and tab_groups is not None:
            context = context_index(
                chunk["user_active_degree"],
                chunk["tab"],
                activity_groups,
                tab_groups,
                tab_count,
            )
            primary_tag = primary_tag[context >= 0]
        counts += np.bincount(primary_tag, minlength=counts.size)
    tags = np.arange(counts.size)
    order = np.lexsort((tags, -counts))
    return order, counts


def main() -> None:
    args = parse_args()
    if args.top_actions <= 0:
        raise ValueError("--top-actions must be positive")

    if args.context_design == "v2":
        activity_groups = V2_ACTIVITY_GROUPS
        activity_names = V2_ACTIVITY_NAMES
        tab_groups = V2_TAB_GROUPS
        tab_names = V2_TAB_NAMES
    else:
        activity_groups = ACTIVITY_GROUPS
        activity_names = ACTIVITY_NAMES
        tab_groups = TAB_GROUPS
        tab_names = TAB_NAMES
    context_count = len(activity_names) * len(tab_names)
    ranked_tags, tag_exposure_counts = rank_top_tags(
        args.root,
        "train",
        args.block,
        args.batch_size,
        activity_groups,
        tab_groups,
        len(tab_names),
    )
    non_padding = ranked_tags[ranked_tags > 0]
    top_tags = non_padding[: args.top_actions].astype(np.int64)
    action_to_index = {int(tag): index for index, tag in enumerate(top_tags)}
    other_index = len(top_tags)
    action_count = len(top_tags) + 1

    counts = np.zeros((BLOCK_COUNT, context_count, action_count), dtype=np.int64)
    clicks = np.zeros_like(counts)
    long_views = np.zeros_like(counts)
    split_block_ranges: dict[str, dict[str, int]] = {}

    for split in DEFAULT_SPLITS:
        print(f"aggregating_split={split}", flush=True)
        data_path, user_path, item_path = split_paths(args.root, split, args.block)
        users = load_user_sequences(user_path)
        items = load_item_categories(item_path)
        split_min_block = BLOCK_COUNT
        split_max_block = -1
        for chunk in iter_joined(data_path, users, items, args.batch_size):
            local_ms = chunk["timestamp_ms"] + 8 * 60 * 60 * 1000
            block_index = (local_ms - START_MS) // BLOCK_MS
            valid = (block_index >= 0) & (block_index < BLOCK_COUNT)
            if not np.all(valid):
                raise ValueError("event timestamps fall outside the frozen range")
            context = context_index(
                chunk["user_active_degree"],
                chunk["tab"],
                activity_groups,
                tab_groups,
                len(tab_names),
            )
            keep = context >= 0
            block_index = block_index[keep]
            context = context[keep]
            primary_tag = chunk["primary_tag"][keep]
            click_values = chunk["click"][keep]
            long_view_values = chunk["long_view"][keep]
            action = np.full(primary_tag.shape, other_index, dtype=np.int64)
            for tag, index in action_to_index.items():
                action[primary_tag == tag] = index
            cell = (block_index * context_count + context) * action_count + action
            minlength = BLOCK_COUNT * context_count * action_count
            counts += np.bincount(cell, minlength=minlength).reshape(counts.shape)
            clicks += np.bincount(
                cell,
                weights=click_values,
                minlength=minlength,
            ).reshape(clicks.shape).round().astype(np.int64)
            long_views += np.bincount(
                cell,
                weights=long_view_values,
                minlength=minlength,
            ).reshape(long_views.shape).round().astype(np.int64)
            split_min_block = min(split_min_block, int(block_index.min()))
            split_max_block = max(split_max_block, int(block_index.max()))
        if split_max_block >= 0:
            split_block_ranges[split] = {
                "first_nonempty": split_min_block,
                "last_nonempty": split_max_block,
            }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_dir / "aggregated.npz",
        counts=counts,
        clicks=clicks,
        long_views=long_views,
    )
    metadata = {
        "dataset": "salmon1802/KuaiRand (third-party processed mirror)",
        "provenance": "KuaiRand_Video_Action HF mirror, block-00000 per split",
        "limitations": [
            "Not the official KuaiRand-Pure release.",
            "No logged propensity scores; policy value is not estimated.",
            "Analysis concerns conditional reward and action-ranking changes.",
        ],
        "timezone": "UTC+08:00",
        "range_start": RANGE_START_LOCAL.isoformat(),
        "range_end_exclusive": RANGE_END_LOCAL.isoformat(),
        "block_minutes": BLOCK_MINUTES,
        "block_count": BLOCK_COUNT,
        "context_count": context_count,
        "context_names": [
            f"{activity}|{tab}"
            for activity in activity_names
            for tab in tab_names
        ],
        "context_design": args.context_design,
        "activity_groups": {
            str(value): activity_names[group]
            for value, group in activity_groups.items()
        },
        "tab_groups": {
            str(value): tab_names[group] for value, group in tab_groups.items()
        },
        "action_count": action_count,
        "top_primary_tags": top_tags.astype(int).tolist(),
        "other_action_index": other_index,
        "training_tag_exposure_counts": {
            str(tag): int(tag_exposure_counts[tag]) for tag in top_tags
        },
        "reward_primary": "long_view",
        "reward_secondary": "click",
        "counts_total": int(counts.sum()),
        "clicks_total": int(clicks.sum()),
        "long_views_total": int(long_views.sum()),
        "split_block_ranges": split_block_ranges,
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"output={args.output_dir / 'aggregated.npz'}")
    print(
        f"contexts={context_count} actions={action_count} "
        f"blocks={BLOCK_COUNT} exposures={int(counts.sum())} "
        f"clicks={int(clicks.sum())} long_views={int(long_views.sum())}"
    )


if __name__ == "__main__":
    main()
