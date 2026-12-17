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

PIPELINE_SCRIPT = SCRIPT.parent / "run_pipeline.py"
PIPELINE_SPEC = importlib.util.spec_from_file_location("run_pipeline", PIPELINE_SCRIPT)
PIPELINE = importlib.util.module_from_spec(PIPELINE_SPEC)
PIPELINE_SPEC.loader.exec_module(PIPELINE)

SFT_FILTER_SCRIPT = SCRIPT.parent / "prepare_sft_dataset.py"
SFT_FILTER_SPEC = importlib.util.spec_from_file_location("prepare_sft_dataset", SFT_FILTER_SCRIPT)
SFT_FILTER = importlib.util.module_from_spec(SFT_FILTER_SPEC)
SFT_FILTER_SPEC.loader.exec_module(SFT_FILTER)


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



class PipelineIntegrityTests(unittest.TestCase):

    def test_sft_filter_excludes_pending_and_low_quality_records(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.jsonl"
            output = root / "reviewed.jsonl"
            records = []
            for index in range(3):
                approved = record(f"approved-{index}", "curated")
                approved["quality"] = 1.0
                records.append(approved)
            pending = record("pending-1", "expanded")
            pending["quality"] = 1.0
            pending["review_status"] = "pending-human-review"
            records.append(pending)
            low_quality = record("low-1", "expanded")
            low_quality["quality"] = 0.7
            low_quality["review_status"] = "approved"
            records.append(low_quality)
            source.write_text("".join(json.dumps(item) + "\n" for item in records), encoding="utf-8")
            report = SFT_FILTER.prepare(source, output)
            self.assertEqual(report["training_examples"], 3)
            self.assertEqual(report["excluded_pending_review"], 1)
            self.assertEqual(report["excluded_low_quality"], 1)
            with output.open("r", encoding="utf-8") as stream:
                self.assertEqual(sum(1 for line in stream if line.strip()), 3)

    def test_holdout_separation_rejects_training_overlap(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.txt"
            phase2 = root / "phase2.jsonl"
            curated = root / "curated.jsonl"
            acceptance = root / "acceptance.jsonl"
            corpus.write_text("conteudo de treinamento sem a frase alvo externa", encoding="utf-8")

            training = [record("train-known", "sft")]
            training[0]["question"] = "pergunta que ja foi treinada"
            phase2.write_text(json.dumps(training[0]) + "\n", encoding="utf-8")

            curated_records = [record(f"curated-{i}", "curated") for i in range(500)]
            curated.write_text("".join(json.dumps(item) + "\n" for item in curated_records), encoding="utf-8")

            cases = []
            for i in range(20):
                item = record(f"p1-{i}", "acceptance")
                item["category"] = "phase1_denoising"
                item["question"] = f"entrada corrompida independente {i}"
                item["answer"] = f"frase limpa independente para teste externo numero {i}"
                cases.append(item)
            for i in range(30):
                item = record(f"p2-{i}", "acceptance")
                item["category"] = "phase2_mixed"
                item["question"] = f"pergunta inedita de conversa {i}"
                cases.append(item)
            for i in range(30):
                item = record(f"p3b-{i}", "acceptance")
                item["category"] = "phase3_basic"
                item["question"] = f"pergunta basica anterior {i}"
                cases.append(item)
            for i in range(20):
                item = record(f"p3d-{i}", "acceptance")
                item["category"] = "phase3_difficult"
                item["question"] = f"pergunta dificil inedita {i}"
                cases.append(item)
            acceptance.write_text("".join(json.dumps(item) + "\n" for item in cases), encoding="utf-8")
            PIPELINE.validate_holdout_separation(corpus, phase2, curated, acceptance)

            cases[20]["question"] = "pergunta que ja foi treinada"
            acceptance.write_text("".join(json.dumps(item) + "\n" for item in cases), encoding="utf-8")
            with self.assertRaises(PIPELINE.PipelineBlocked):
                PIPELINE.validate_holdout_separation(corpus, phase2, curated, acceptance)


    def test_stage_config_tracks_initial_checkpoint_content(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset.jsonl"
            initial = root / "initial.g3ckpt"
            dataset.write_text("dataset", encoding="utf-8")
            initial.write_bytes(b"weights-a")
            first = PIPELINE.stage_config(dataset, initial, 5, 1.0e-4, 2, 0.25, 42)
            initial.write_bytes(b"weights-b")
            second = PIPELINE.stage_config(dataset, initial, 5, 1.0e-4, 2, 0.25, 42)
            self.assertNotEqual(first["initial_checkpoint_sha256"],
                                second["initial_checkpoint_sha256"])

    def test_review_template_is_bound_to_model_and_acceptance_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            acceptance = root / "acceptance.jsonl"
            model = root / "candidate.morok"
            baseline = root / "baseline.morok"
            review = root / "phase3.template.tsv"
            cases = []
            for category, count, prefix in (
                ("phase3_basic", 30, "basic"),
                ("phase3_difficult", 20, "difficult"),
            ):
                for i in range(count):
                    item = record(f"{prefix}-{i}", "acceptance")
                    item["category"] = category
                    cases.append(item)
            acceptance.write_text("".join(json.dumps(item) + "\n" for item in cases), encoding="utf-8")
            model.write_bytes(b"candidate")
            baseline.write_bytes(b"baseline")
            PIPELINE.review_template(acceptance, "phase3", review, model, baseline)
            contents = review.read_text(encoding="utf-8")
            self.assertIn(f"# acceptance_sha256={PIPELINE.sha256(acceptance)}", contents)
            self.assertIn(f"# candidate_model_sha256={PIPELINE.sha256(model)}", contents)
            self.assertEqual(sum("\tTODO" in line for line in contents.splitlines()), 50)
            PIPELINE.validate_review_manifest(review, acceptance, model, baseline)
            model.write_bytes(b"changed-candidate")
            with self.assertRaises(PIPELINE.PipelineBlocked):
                PIPELINE.validate_review_manifest(review, acceptance, model, baseline)


if __name__ == "__main__":
    unittest.main()
