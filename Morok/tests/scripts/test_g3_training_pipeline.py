#!/usr/bin/env python3
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[2] / "Gerações" / "G3" / "training" / "scripts" / "prepare_refinement.py"
SPEC = importlib.util.spec_from_file_location("prepare_refinement", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def record(identifier: str, source: str) -> dict:
    return {
        "example_id": identifier,
        "group_id": identifier,
        "category": "general",
        "question": f"Pergunta unica {identifier}",
        "answer": f"Resposta unica {identifier}",
        "source": source,
        "language": "pt-BR",
        "dataset_version": "test-v1",
    }


class PrepareRefinementTests(unittest.TestCase):
    def test_combines_curated_and_train_only_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            curated = root / "curated.jsonl"
            replay = root / "replay.jsonl"
            output = root / "combined.jsonl"
            curated.write_text("".join(json.dumps(record(f"c{i}", "curated")) + "\n" for i in range(500)), encoding="utf-8")
            replay.write_text("".join(json.dumps(record(f"r{i}", "phase2-replay:approved")) + "\n" for i in range(30)), encoding="utf-8")
            self.assertEqual(MODULE.prepare(curated, replay, output), (500, 30))
            self.assertEqual(len(MODULE.load_jsonl(output)), 530)

    def test_rejects_curated_dataset_outside_planned_range(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            curated = root / "curated.jsonl"
            replay = root / "replay.jsonl"
            output = root / "combined.jsonl"
            curated.write_text(json.dumps(record("c0", "curated")) + "\n", encoding="utf-8")
            replay.write_text(json.dumps(record("r0", "phase2-replay:approved")) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                MODULE.prepare(curated, replay, output)


if __name__ == "__main__":
    unittest.main()
