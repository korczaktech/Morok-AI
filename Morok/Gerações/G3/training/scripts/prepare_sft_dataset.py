#!/usr/bin/env python3
"""Create a training-only SFT dataset from fully reviewed G3 records."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile


REQUIRED = (
    "example_id", "group_id", "category", "question", "answer",
    "source", "language", "dataset_version",
)
APPROVED_REVIEW_STATUSES = {
    "approved", "reviewed", "human-reviewed", "human_reviewed",
}


def prepare(source_path: Path, output_path: Path) -> dict[str, int]:
    included: list[dict] = []
    excluded_pending = 0
    excluded_low_quality = 0
    excluded_sensitive = 0
    excluded_unreviewed = 0
    seen_ids: set[str] = set()
    seen_groups: set[str] = set()

    with source_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError(f"{source_path}:{line_number}: blank JSONL line")
            item = json.loads(line)
            if not isinstance(item, dict):
                raise ValueError(f"{source_path}:{line_number}: each row must be an object")
            missing = [key for key in REQUIRED if not isinstance(item.get(key), str) or not item[key].strip()]
            if missing:
                raise ValueError(f"{source_path}:{line_number}: missing fields: {', '.join(missing)}")

            if item.get("sensitive", False):
                excluded_sensitive += 1
                continue
            review_status = item.get("review_status")
            if review_status is not None:
                if not isinstance(review_status, str):
                    excluded_unreviewed += 1
                    continue
                normalized_status = review_status.strip().casefold()
                if normalized_status in {"pending", "pending-human-review", "pending_human_review"}:
                    excluded_pending += 1
                    continue
                if normalized_status not in APPROVED_REVIEW_STATUSES:
                    excluded_unreviewed += 1
                    continue

            try:
                quality = float(item.get("quality", 1.0))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{source_path}:{line_number}: invalid quality") from exc
            if not 0.0 <= quality <= 1.0:
                raise ValueError(f"{source_path}:{line_number}: quality outside [0,1]")
            if quality < 1.0:
                excluded_low_quality += 1
                continue

            example_id = item["example_id"]
            group_id = item["group_id"]
            if example_id in seen_ids:
                raise ValueError(f"duplicate approved example_id: {example_id}")
            if group_id in seen_groups:
                raise ValueError(f"duplicate approved group_id: {group_id}")
            seen_ids.add(example_id)
            seen_groups.add(group_id)
            included.append(item)

    if len(included) < 3:
        raise ValueError(
            f"fewer than three fully reviewed SFT examples remain: {len(included)}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=output_path.name + ".", suffix=".tmp", dir=output_path.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as target:
            for item in included:
                target.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary_name, output_path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise

    with output_path.open("r", encoding="utf-8") as verified:
        verified_count = sum(1 for line in verified if line.strip())
    if verified_count != len(included):
        raise RuntimeError("filtered SFT dataset failed post-write verification")

    return {
        "source_examples": len(included) + excluded_pending + excluded_low_quality +
                           excluded_sensitive + excluded_unreviewed,
        "training_examples": len(included),
        "excluded_pending_review": excluded_pending,
        "excluded_low_quality": excluded_low_quality,
        "excluded_sensitive": excluded_sensitive,
        "excluded_unreviewed": excluded_unreviewed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        report = prepare(args.source, args.output)
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        parser.exit(1, f"prepare_sft_dataset: {exc}\n")
    report["output_examples"] = report["training_examples"]
    report["output"] = str(args.output)
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
