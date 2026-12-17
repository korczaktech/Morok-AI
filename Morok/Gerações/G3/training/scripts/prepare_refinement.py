#!/usr/bin/env python3
"""Combine curated difficult SFT examples with replay exported from phase-2 train split."""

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


def load_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"{path}:{line_number}: each record must be an object")
            missing = [key for key in REQUIRED if not isinstance(item.get(key), str) or not item[key]]
            if missing:
                raise ValueError(f"{path}:{line_number}: missing/empty fields: {', '.join(missing)}")
            records.append(item)
    return records


def prepare(curated_path: Path, replay_path: Path, output_path: Path) -> tuple[int, int]:
    curated = load_jsonl(curated_path)
    replay = load_jsonl(replay_path)
    if not 500 <= len(curated) <= 1000:
        raise ValueError(f"curated dataset must contain 500-1000 examples; got {len(curated)}")
    if not replay:
        raise ValueError("replay dataset is empty; phase-2 training examples are required")
    if any(not item["source"].startswith("phase2-replay:") for item in replay):
        raise ValueError("replay dataset must originate from morok-g3-prepare-replay")
    if any(item.get("sensitive", False) or float(item.get("quality", 1.0)) != 1.0
           for item in curated):
        raise ValueError("curated difficult examples must be non-sensitive and fully reviewed")
    if any(item.get("review_status") is not None and
           str(item["review_status"]).strip().casefold() not in
           {"approved", "reviewed", "human-reviewed", "human_reviewed"}
           for item in curated):
        raise ValueError("curated difficult examples contain a pending or unapproved review status")
    if any(item.get("sensitive", False) for item in replay):
        raise ValueError("sensitive phase-2 examples cannot be replayed into phase 3")

    ids: set[str] = set()
    questions: set[str] = set()
    merged: list[dict] = []
    for item in curated:
        if item["example_id"] in ids:
            raise ValueError(f"duplicate curated example_id: {item['example_id']}")
        ids.add(item["example_id"])
        normalized_question = " ".join(item["question"].casefold().split())
        if normalized_question in questions:
            raise ValueError(f"duplicate curated question: {item['example_id']}")
        questions.add(normalized_question)
        merged.append(item)

    for item in replay:
        if item["example_id"] in ids:
            raise ValueError(f"duplicate replay example_id: {item['example_id']}")
        normalized_question = " ".join(item["question"].casefold().split())
        if normalized_question in questions:
            raise ValueError(f"replay question duplicates a curated question: {item['example_id']}")
        ids.add(item["example_id"])
        questions.add(normalized_question)
        merged.append(item)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=output_path.name + ".", suffix=".tmp", dir=output_path.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            for item in merged:
                stream.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, output_path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise

    verified = load_jsonl(output_path)
    if len(verified) != len(merged):
        raise RuntimeError("merged phase-3 dataset failed post-write verification")
    return len(curated), len(replay)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("curated", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        curated_count, replay_count = prepare(args.curated, args.replay, args.output)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"prepare_refinement: {exc}\n")
    print(json.dumps({
        "curated_examples": curated_count,
        "replay_examples": replay_count,
        "total_examples": curated_count + replay_count,
        "output": str(args.output),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
