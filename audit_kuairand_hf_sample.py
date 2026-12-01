"""Audit a small KuaiRand HF sample for thesis feasibility.

The audit streams event rows and checks sequence alignment, feedback rates,
item-category coverage, and fixed 12/24-hour window density. It does not tune
detector thresholds or run a change detector.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq


DEFAULT_SPLITS = ("train", "valid", "test")
LABELS = [
    "is_click",
    "is_like",
    "is_follow",
    "is_comment",
    "is_forward",
    "long_view",
]
CATEGORY_COLUMNS = ("video_type", "primary_tag", "music_type", "duration_bucket")
CHINA_TZ = timezone(timedelta(hours=8))
DAY_MS = 24 * 60 * 60 * 1000
HALFDAY_MS = 12 * 60 * 60 * 1000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/kuairand/hf_sample"),
    )
    parser.add_argument(
        "--metadata-root",
        type=Path,
        default=Path("data/kuairand/hf_metadata"),
    )
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=250_000)
    parser.add_argument(
        "--splits",
        nargs="+",
        default=list(DEFAULT_SPLITS),
        choices=list(DEFAULT_SPLITS),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/kuairand_sample_audit.json"),
    )
    return parser.parse_args()


def iso_timestamp(timestamp_ms: int) -> str:
    return datetime.fromtimestamp(timestamp_ms / 1000, tz=CHINA_TZ).isoformat()


def iso_local_bucket(bucket_index: int, bucket_ms: int) -> str:
    epoch = datetime(1970, 1, 1, tzinfo=CHINA_TZ)
    return (epoch + timedelta(milliseconds=bucket_index * bucket_ms)).isoformat()


def quantiles(values: np.ndarray) -> dict[str, float | int]:
    if values.size == 0:
        return {"count": 0, "min": 0, "p25": 0, "median": 0, "p75": 0, "max": 0}
    return {
        "count": int(values.size),
        "min": float(np.min(values)),
        "p25": float(np.quantile(values, 0.25)),
        "median": float(np.median(values)),
        "p75": float(np.quantile(values, 0.75)),
        "max": float(np.max(values)),
    }


def load_action_lookup(metadata_root: Path) -> np.ndarray:
    metadata = json.loads((metadata_root / "meta_data.json").read_text("utf-8"))
    action_vocab = metadata["action_vocab"]
    label_set = set(LABELS)
    lookup = np.full(1 << len(LABELS), -1, dtype=np.int16)
    for name, action_id in action_vocab.items():
        tokens = {token for token in name.split("|") if token in label_set}
        mask = 0
        for bit, label in enumerate(LABELS):
            if label in tokens:
                mask |= 1 << bit
        if lookup[mask] not in (-1, action_id):
            raise ValueError(f"duplicate action encoding for mask {mask}")
        lookup[mask] = action_id
    if np.any(lookup < 0):
        missing = np.flatnonzero(lookup < 0).tolist()
        raise ValueError(f"action vocabulary is incomplete: masks={missing}")
    return lookup


def load_user_sequences(path: Path) -> dict[str, Any]:
    table = pq.read_table(
        path,
        columns=["user_index", "full_item_seq", "full_action_seq", "full_timestamp_seq"],
    )
    user_index = table["user_index"].to_numpy(zero_copy_only=False).astype(np.int64)
    if len(np.unique(user_index)) != len(user_index):
        raise ValueError("user_index must be unique within a block")

    item_array = table["full_item_seq"].combine_chunks()
    action_array = table["full_action_seq"].combine_chunks()
    timestamp_array = table["full_timestamp_seq"].combine_chunks()
    item_offsets = item_array.offsets.to_numpy(zero_copy_only=False).astype(np.int64)
    action_offsets = action_array.offsets.to_numpy(zero_copy_only=False).astype(np.int64)
    timestamp_offsets = (
        timestamp_array.offsets.to_numpy(zero_copy_only=False).astype(np.int64)
    )
    item_lengths = item_offsets[1:] - item_offsets[:-1]
    action_lengths = action_offsets[1:] - action_offsets[:-1]
    timestamp_lengths = timestamp_offsets[1:] - timestamp_offsets[:-1]
    if not (
        np.array_equal(item_lengths, action_lengths)
        and np.array_equal(item_lengths, timestamp_lengths)
    ):
        raise ValueError("item/action/timestamp sequence lengths differ")

    number_of_users = int(np.max(user_index)) + 1
    offset_by_user = np.full(number_of_users, -1, dtype=np.int64)
    length_by_user = np.zeros(number_of_users, dtype=np.int64)
    offset_by_user[user_index] = timestamp_offsets[:-1]
    length_by_user[user_index] = timestamp_lengths
    if np.any(offset_by_user < 0):
        raise ValueError("user_index values must be dense from zero")

    flat_timestamp = (
        timestamp_array.values.to_numpy(zero_copy_only=False).astype(np.int64)
    )
    flat_item = item_array.values.to_numpy(zero_copy_only=False).astype(np.int64)
    flat_action = action_array.values.to_numpy(zero_copy_only=False).astype(np.int16)

    same_user = np.ones(flat_timestamp.size, dtype=bool)
    same_user[timestamp_offsets[1:-1]] = False
    nondecreasing = np.diff(flat_timestamp) >= 0
    monotonic_violations = int(np.count_nonzero(~nondecreasing[same_user[1:]]))

    return {
        "rows": table.num_rows,
        "events": int(flat_timestamp.size),
        "min_timestamp_ms": int(flat_timestamp.min()),
        "max_timestamp_ms": int(flat_timestamp.max()),
        "nondecreasing_violations": monotonic_violations,
        "offset_by_user": offset_by_user,
        "length_by_user": length_by_user,
        "flat_timestamp": flat_timestamp,
        "flat_item": flat_item,
        "flat_action": flat_action,
    }


def load_item_categories(path: Path) -> dict[str, Any]:
    table = pq.read_table(path, columns=["item_index", *CATEGORY_COLUMNS])
    item_index = table["item_index"].to_numpy(zero_copy_only=False).astype(np.int64)
    array_size = int(item_index.max()) + 1
    categories: dict[str, np.ndarray] = {}
    raw_counts: dict[str, dict[str, int]] = {}
    for name in CATEGORY_COLUMNS:
        values = table[name].to_numpy(zero_copy_only=False).astype(np.int32)
        dense = np.zeros(array_size, dtype=np.int32)
        dense[item_index] = values
        categories[name] = dense
        unique, counts = np.unique(values, return_counts=True)
        raw_counts[name] = {
            str(int(value)): int(count) for value, count in zip(unique, counts)
        }
    return {
        "rows": table.num_rows,
        "array_size": array_size,
        "categories": categories,
        "raw_counts": raw_counts,
    }


def positive_cell_counts(
    exposures: np.ndarray,
    positives: np.ndarray,
) -> dict[str, int]:
    result: dict[str, int] = {}
    for min_exposure in (10, 25, 50, 100, 500):
        for min_positive in (1, 5, 10, 20):
            key = f"exp>={min_exposure}_pos>={min_positive}"
            result[key] = int(
                np.count_nonzero(
                    (exposures >= min_exposure) & (positives >= min_positive)
                )
            )
    return result


def empty_category_arrays(
    window_count: int,
    category_count: int,
) -> dict[str, np.ndarray]:
    shape = (window_count, category_count + 1)
    return {
        "exposures": np.zeros(shape, dtype=np.int64),
        "click": np.zeros(shape, dtype=np.float64),
        "long_view": np.zeros(shape, dtype=np.float64),
    }


def audit_split(
    root: Path,
    split: str,
    block: int,
    batch_size: int,
    action_lookup: np.ndarray,
) -> dict[str, Any]:
    data_path = root / split / "data" / f"part-{block:05d}.parquet"
    user_path = root / split / "user_info" / f"part-{block:05d}.parquet"
    item_path = root / split / "item_info" / f"part-{block:05d}.parquet"
    for path in (data_path, user_path, item_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    users = load_user_sequences(user_path)
    items = load_item_categories(item_path)
    parquet = pq.ParquetFile(data_path)

    label_sums = {label: 0.0 for label in LABELS}
    hour_counts = np.zeros(25, dtype=np.int64)
    day_of_week_counts = np.zeros(8, dtype=np.int64)
    user_active_degree_counts = np.zeros(16, dtype=np.int64)
    is_lowactive_period_counts = np.zeros(4, dtype=np.int64)
    tab_counts = np.zeros(16, dtype=np.int64)
    data_users: set[int] = set()
    seq_min = np.iinfo(np.int64).max
    seq_max = np.iinfo(np.int64).min
    min_timestamp = np.iinfo(np.int64).max
    max_timestamp = np.iinfo(np.int64).min
    item_mismatches = 0
    action_mismatches = 0
    sequence_index_errors = 0
    observed_rows = 0
    day_exposures: Counter[int] = Counter()
    halfday_exposures: Counter[int] = Counter()

    columns = [
        "user_index",
        "item_index",
        "seq_len",
        "hour",
        "day_of_week",
        "user_active_degree",
        "is_lowactive_period",
        "tab",
        *LABELS,
    ]
    for batch in parquet.iter_batches(batch_size=batch_size, columns=columns):
        observed_rows += batch.num_rows
        user_index = batch.column("user_index").to_numpy(zero_copy_only=False)
        item_index = batch.column("item_index").to_numpy(zero_copy_only=False)
        seq_len = batch.column("seq_len").to_numpy(zero_copy_only=False).astype(np.int64)
        hour = batch.column("hour").to_numpy(zero_copy_only=False).astype(np.int64)
        day_of_week = (
            batch.column("day_of_week")
            .to_numpy(zero_copy_only=False)
            .astype(np.int64)
        )
        user_active_degree = (
            batch.column("user_active_degree")
            .to_numpy(zero_copy_only=False)
            .astype(np.int64)
        )
        is_lowactive_period = (
            batch.column("is_lowactive_period")
            .to_numpy(zero_copy_only=False)
            .astype(np.int64)
        )
        tab = batch.column("tab").to_numpy(zero_copy_only=False).astype(np.int64)
        labels = np.column_stack(
            [
                batch.column(label).to_numpy(zero_copy_only=False)
                for label in LABELS
            ]
        )

        data_users.update(np.unique(user_index).tolist())
        seq_min = min(seq_min, int(seq_len.min()))
        seq_max = max(seq_max, int(seq_len.max()))
        hour_counts += np.bincount(hour, minlength=len(hour_counts))
        day_of_week_counts += np.bincount(
            day_of_week,
            minlength=len(day_of_week_counts),
        )
        user_active_degree_counts += np.bincount(
            user_active_degree,
            minlength=len(user_active_degree_counts),
        )
        is_lowactive_period_counts += np.bincount(
            is_lowactive_period,
            minlength=len(is_lowactive_period_counts),
        )
        tab_counts += np.bincount(tab, minlength=len(tab_counts))
        for index, label in enumerate(LABELS):
            label_sums[label] += float(labels[:, index].sum(dtype=np.float64))

        user_lengths = users["length_by_user"][user_index]
        invalid = seq_len >= user_lengths
        sequence_index_errors += int(np.count_nonzero(invalid))
        safe_seq_len = np.minimum(seq_len, np.maximum(user_lengths - 1, 0))
        flat_index = users["offset_by_user"][user_index] + safe_seq_len
        item_mismatches += int(
            np.count_nonzero(users["flat_item"][flat_index] != item_index)
        )

        flags = labels > 0.5
        bitmask = np.zeros(flags.shape[0], dtype=np.int16)
        for bit in range(flags.shape[1]):
            bitmask |= flags[:, bit].astype(np.int16) << bit
        action_mismatches += int(
            np.count_nonzero(
                action_lookup[bitmask] != users["flat_action"][flat_index]
            )
        )

        timestamps = users["flat_timestamp"][flat_index]
        min_timestamp = min(min_timestamp, int(timestamps.min()))
        max_timestamp = max(max_timestamp, int(timestamps.max()))
        local_ms = timestamps + 8 * 60 * 60 * 1000
        day_index = local_ms // DAY_MS
        halfday_index = local_ms // HALFDAY_MS
        for day, count in zip(*np.unique(day_index, return_counts=True)):
            day_exposures[int(day)] += int(count)
        for halfday, count in zip(*np.unique(halfday_index, return_counts=True)):
            halfday_exposures[int(halfday)] += int(count)

    day_values = sorted(day_exposures)
    halfday_values = sorted(halfday_exposures)
    category_window_stats: dict[str, Any] = {}
    category_arrays = {
        category_name: {
            "daily": empty_category_arrays(
                len(day_values),
                int(items["categories"][category_name].max()),
            ),
            "halfday": empty_category_arrays(
                len(halfday_values),
                int(items["categories"][category_name].max()),
            ),
        }
        for category_name in CATEGORY_COLUMNS
    }

    for batch in parquet.iter_batches(
        batch_size=batch_size,
        columns=["user_index", "item_index", "seq_len", "is_click", "long_view"],
    ):
        user_index = batch.column("user_index").to_numpy(zero_copy_only=False)
        item_index = batch.column("item_index").to_numpy(zero_copy_only=False)
        seq_len = batch.column("seq_len").to_numpy(zero_copy_only=False).astype(np.int64)
        user_lengths = users["length_by_user"][user_index]
        safe_seq_len = np.minimum(seq_len, np.maximum(user_lengths - 1, 0))
        flat_index = users["offset_by_user"][user_index] + safe_seq_len
        timestamps = users["flat_timestamp"][flat_index]
        local_ms = timestamps + 8 * 60 * 60 * 1000
        day_position = np.searchsorted(day_values, local_ms // DAY_MS)
        halfday_position = np.searchsorted(halfday_values, local_ms // HALFDAY_MS)
        click = batch.column("is_click").to_numpy(zero_copy_only=False)
        long_view = batch.column("long_view").to_numpy(zero_copy_only=False)

        for category_name, category_lookup in items["categories"].items():
            category = category_lookup[item_index].astype(np.int64)
            for window_name, positions, window_values in (
                ("daily", day_position, len(day_values)),
                ("halfday", halfday_position, len(halfday_values)),
            ):
                category_count = category_lookup.max() + 1
                flat_cell = positions * category_count + category
                minlength = window_values * category_count
                store = category_arrays[category_name][window_name]
                store["exposures"] += np.bincount(
                    flat_cell,
                    minlength=minlength,
                ).reshape(store["exposures"].shape)
                store["click"] += np.bincount(
                    flat_cell,
                    weights=click,
                    minlength=minlength,
                ).reshape(store["click"].shape)
                store["long_view"] += np.bincount(
                    flat_cell,
                    weights=long_view,
                    minlength=minlength,
                ).reshape(store["long_view"].shape)

    for category_name in CATEGORY_COLUMNS:
        daily = category_arrays[category_name]["daily"]
        halfday = category_arrays[category_name]["halfday"]
        category_window_stats[category_name] = {
            "daily": {
                "windows": len(day_values),
                "exposures_per_window": quantiles(
                    daily["exposures"].sum(axis=1)
                ),
                "clickable_cells": positive_cell_counts(
                    daily["exposures"][:, 1:],
                    daily["click"][:, 1:],
                ),
                "long_view_cells": positive_cell_counts(
                    daily["exposures"][:, 1:],
                    daily["long_view"][:, 1:],
                ),
            },
            "halfday": {
                "windows": len(halfday_values),
                "exposures_per_window": quantiles(
                    halfday["exposures"].sum(axis=1)
                ),
                "clickable_cells": positive_cell_counts(
                    halfday["exposures"][:, 1:],
                    halfday["click"][:, 1:],
                ),
                "long_view_cells": positive_cell_counts(
                    halfday["exposures"][:, 1:],
                    halfday["long_view"][:, 1:],
                ),
            },
        }

    item_column = parquet.read(columns=["item_index"])["item_index"].combine_chunks()
    unique_items = int(pc.count_distinct(item_column).as_py())
    return {
        "rows": observed_rows,
        "unique_data_users": len(data_users),
        "unique_data_items": unique_items,
        "sequence_index_errors": sequence_index_errors,
        "item_sequence_mismatches": item_mismatches,
        "action_sequence_mismatches": action_mismatches,
        "event_timestamp_range": {
            "min_ms": min_timestamp,
            "max_ms": max_timestamp,
            "min": iso_timestamp(min_timestamp),
            "max": iso_timestamp(max_timestamp),
        },
        "full_history_timestamp_range": {
            "min_ms": users["min_timestamp_ms"],
            "max_ms": users["max_timestamp_ms"],
            "min": iso_timestamp(users["min_timestamp_ms"]),
            "max": iso_timestamp(users["max_timestamp_ms"]),
        },
        "full_history_events": users["events"],
        "full_history_nondecreasing_violations": users[
            "nondecreasing_violations"
        ],
        "seq_len_range": [seq_min, seq_max],
        "feedback_counts": {
            label: int(round(label_sums[label])) for label in LABELS
        },
        "feedback_rates": {
            label: label_sums[label] / observed_rows for label in LABELS
        },
        "hour_counts": {
            str(index): int(value) for index, value in enumerate(hour_counts)
        },
        "day_of_week_counts": {
            str(index): int(value) for index, value in enumerate(day_of_week_counts)
        },
        "context_feature_counts": {
            "user_active_degree": {
                str(index): int(value)
                for index, value in enumerate(user_active_degree_counts)
            },
            "is_lowactive_period": {
                str(index): int(value)
                for index, value in enumerate(is_lowactive_period_counts)
            },
            "tab": {
                str(index): int(value) for index, value in enumerate(tab_counts)
            },
        },
        "daily_exposures": {
            iso_local_bucket(int(day), DAY_MS): value
            for day, value in sorted(day_exposures.items())
        },
        "halfday_exposures": {
            iso_local_bucket(int(halfday), HALFDAY_MS): value
            for halfday, value in sorted(halfday_exposures.items())
        },
        "item_info_rows": items["rows"],
        "item_info_raw_counts": items["raw_counts"],
        "category_windows": category_window_stats,
    }


def main() -> None:
    args = parse_args()
    if args.block < 0:
        raise ValueError("--block must be non-negative")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")

    action_lookup = load_action_lookup(args.metadata_root)
    summary = {
        "dataset": "salmon1802/KuaiRand (third-party processed mirror)",
        "block": args.block,
        "timezone": "UTC+08:00",
        "splits": {
            split: audit_split(
                args.root,
                split,
                args.block,
                args.batch_size,
                action_lookup,
            )
            for split in args.splits
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"wrote={args.output}")


if __name__ == "__main__":
    main()
