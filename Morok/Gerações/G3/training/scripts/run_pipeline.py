#!/usr/bin/env python3
"""Run the three-stage G3 supervised cycle with explicit acceptance gates."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


SCRIPT_DIR = Path(__file__).resolve().parent
PREPARE_REFINEMENT = SCRIPT_DIR / "prepare_refinement.py"
PREPARE_SFT = SCRIPT_DIR / "prepare_sft_dataset.py"


class PipelineBlocked(RuntimeError):
    pass


def run(command: list[str], *, allow_gate_failure: bool = False) -> int:
    print("+ " + " ".join(str(part) for part in command), flush=True)
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0 and not allow_gate_failure:
        raise PipelineBlocked(
            f"command failed with exit code {completed.returncode}: {command[0]}"
        )
    return completed.returncode


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl_records(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            if not isinstance(item, dict):
                raise PipelineBlocked(f"{path}:{line_number}: each JSONL row must be an object")
            records.append(item)
    return records


def normalize_text(value: str) -> str:
    return " ".join(value.casefold().split())


def validate_holdout_separation(corpus: Path, phase2_dataset: Path,
                                phase3_curated: Path,
                                acceptance_dataset: Path) -> None:
    phase2_records = load_jsonl_records(phase2_dataset)
    curated_records = load_jsonl_records(phase3_curated)
    acceptance_records = load_jsonl_records(acceptance_dataset)
    allowed_categories = {
        "phase1_denoising", "phase2_mixed", "phase3_basic", "phase3_difficult"
    }
    acceptance_ids = [item.get("example_id") for item in acceptance_records]
    if any(not isinstance(value, str) or not value for value in acceptance_ids) or len(set(acceptance_ids)) != len(acceptance_ids):
        raise PipelineBlocked("acceptance dataset must have globally unique, non-empty example_id values")
    if any(item.get("category") not in allowed_categories for item in acceptance_records):
        raise PipelineBlocked("acceptance dataset contains an unknown category")
    if not 500 <= len(curated_records) <= 1000:
        raise PipelineBlocked(
            f"phase-3 curated dataset must contain 500-1000 examples; got {len(curated_records)}"
        )
    if any(item.get("sensitive", False) or float(item.get("quality", 1.0)) != 1.0
           for item in curated_records):
        raise PipelineBlocked("phase-3 curated examples must be non-sensitive and fully reviewed (quality=1.0)")
    if any(item.get("review_status") is not None and
           str(item["review_status"]).strip().casefold() not in
           {"approved", "reviewed", "human-reviewed", "human_reviewed"}
           for item in curated_records):
        raise PipelineBlocked("phase-3 curated dataset contains pending or unapproved review status")
    if any(item.get("sensitive", False) or float(item.get("quality", 1.0)) != 1.0
           for item in acceptance_records):
        raise PipelineBlocked("acceptance cases must be non-sensitive and fully reviewed (quality=1.0)")
    if any(item.get("review_status") is not None and
           str(item["review_status"]).strip().casefold() not in
           {"approved", "reviewed", "human-reviewed", "human_reviewed"}
           for item in acceptance_records):
        raise PipelineBlocked("acceptance suite contains pending or unapproved human review status")

    phase2_questions: set[str] = set()
    for item in phase2_records:
        if isinstance(item.get("question"), str):
            phase2_questions.add(normalize_text(item["question"]))
        for variant in item.get("question_variants", []):
            if isinstance(variant, str):
                phase2_questions.add(normalize_text(variant))
    curated_questions: set[str] = set()
    for item in curated_records:
        if isinstance(item.get("question"), str):
            curated_questions.add(normalize_text(item["question"]))
        for variant in item.get("question_variants", []):
            if isinstance(variant, str):
                curated_questions.add(normalize_text(variant))

    corpus_text = normalize_text(corpus.read_text(encoding="utf-8"))
    phase2_holdout_questions: set[str] = set()
    phase3_basic_questions: set[str] = set()
    phase3_difficult_questions: set[str] = set()
    phase1_targets: set[str] = set()
    for item in acceptance_records:
        category = item.get("category")
        question = normalize_text(str(item.get("question", "")))
        answer = normalize_text(str(item.get("answer", "")))
        if category == "phase2_mixed":
            if question in phase2_holdout_questions:
                raise PipelineBlocked("phase-2 acceptance suite contains duplicate questions")
            phase2_holdout_questions.add(question)
        elif category == "phase3_basic":
            if question in phase3_basic_questions:
                raise PipelineBlocked("phase-3 basic suite contains duplicate questions")
            phase3_basic_questions.add(question)
        elif category == "phase3_difficult":
            if question in phase3_difficult_questions:
                raise PipelineBlocked("phase-3 difficult suite contains duplicate questions")
            phase3_difficult_questions.add(question)
        elif category == "phase1_denoising":
            if answer in phase1_targets:
                raise PipelineBlocked("phase-1 denoising suite contains duplicate clean targets")
            phase1_targets.add(answer)
    if phase3_basic_questions & phase3_difficult_questions:
        raise PipelineBlocked("phase-3 basic and difficult acceptance suites contain duplicate questions")
    if phase2_holdout_questions & phase3_difficult_questions:
        raise PipelineBlocked("phase-2 and phase-3 difficult holdout suites contain duplicate questions")
    for item in acceptance_records:
        category = item.get("category")
        question = normalize_text(str(item.get("question", "")))
        answer = normalize_text(str(item.get("answer", "")))
        if category == "phase1_denoising" and len(answer) >= 24 and answer in corpus_text:
            raise PipelineBlocked(
                f"phase-1 holdout target appears in the denoising corpus: {item.get('example_id')}"
            )
        if category == "phase2_mixed" and question in phase2_questions:
            raise PipelineBlocked(
                f"phase-2 holdout question appears in the SFT dataset: {item.get('example_id')}"
            )
        if category == "phase3_difficult":
            if question in phase2_questions or question in curated_questions or question in phase2_holdout_questions:
                raise PipelineBlocked(
                    f"phase-3 difficult holdout appears in a training dataset: {item.get('example_id')}"
                )


def load_acceptance_cases(path: Path, phase: str) -> list[str]:
    categories = {
        "phase1": {"phase1_denoising"},
        "phase2": {"phase2_mixed"},
        "phase3": {"phase3_basic", "phase3_difficult"},
    }[phase]
    ids: list[str] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("category") in categories:
                ids.append(item["example_id"])
    expected = {"phase1": 20, "phase2": 30, "phase3": 50}[phase]
    if len(ids) != expected:
        raise PipelineBlocked(
            f"{phase} acceptance suite requires {expected} cases; found {len(ids)}"
        )
    if len(set(ids)) != len(ids):
        raise PipelineBlocked(f"{phase} acceptance suite contains duplicate example_id values")
    return ids


def stage_config(dataset: Path, initial: Path | None, epochs: int,
                 learning_rate: float, patience: int,
                 question_corruption_rate: float, seed: int) -> dict:
    return {
        "dataset_sha256": sha256(dataset),
        "initial_checkpoint": str(initial.resolve()) if initial else None,
        "initial_checkpoint_sha256": sha256(initial) if initial is not None else None,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "minimum_learning_rate": 1.0e-5,
        "early_stopping_patience": patience,
        "early_stopping_min_delta": 1.0e-4,
        "overfit_patience": 2,
        "overfit_min_delta": 1.0e-4,
        "question_corruption_rate": question_corruption_rate,
        "seed": seed,
    }


def train_stage(name: str, dataset: Path, initial: Path | None, run_dir: Path,
                train_executable: Path, export_executable: Path,
                epochs: int, learning_rate: float,
                patience: int, question_corruption_rate: float,
                seed: int) -> tuple[Path, Path]:
    stage_dir = run_dir / name
    stage_dir.mkdir(parents=True, exist_ok=True)
    model = stage_dir / f"{name}.morok"
    last = stage_dir / f"{name}.last.g3ckpt"
    best = stage_dir / f"{name}.best.g3ckpt"
    metrics = stage_dir / f"{name}.metrics.jsonl"
    manifest = stage_dir / "run-config.json"
    completion = stage_dir / "training-complete.json"
    config = stage_config(
        dataset, initial, epochs, learning_rate, patience,
        question_corruption_rate, seed)

    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != config:
        raise PipelineBlocked(
            f"{name} artifacts exist with a different config; use a new --run-dir"
        )
    if not manifest.exists():
        if any(path.exists() for path in (model, last, best, completion)):
            raise PipelineBlocked(
                f"{name} has untracked partial artifacts; inspect them or use a new --run-dir"
            )
        manifest.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    if model.exists() and not best.exists():
        raise PipelineBlocked(f"{name} model exists but its best checkpoint is missing")
    if model.exists() and best.exists():
        expected_completion = {
            "model_sha256": sha256(model),
            "best_checkpoint_sha256": sha256(best),
        }
        if completion.exists():
            if json.loads(completion.read_text(encoding="utf-8")) != expected_completion:
                raise PipelineBlocked(f"{name} artifacts do not match their completion manifest")
        else:
            completion.write_text(json.dumps(expected_completion, indent=2) + "\n",
                                  encoding="utf-8")
        print(f"{name}: reusing completed artifacts; no retraining.", flush=True)
        return model, best

    if best.exists() and not model.exists() and completion.exists():
        run([str(export_executable), str(best), str(model)])
        completion.write_text(json.dumps({
            "model_sha256": sha256(model), "best_checkpoint_sha256": sha256(best)
        }, indent=2) + "\n", encoding="utf-8")
        return model, best

    if best.exists() and not last.exists():
        # The last atomic write may have been interrupted after best was persisted.
        # Restarting from best is safe; it may repeat epochs but cannot lose best weights.
        shutil.copy2(best, last)

    command = [
        str(train_executable), str(dataset), str(metrics), str(model),
        str(epochs), str(seed),
        f"--checkpoint={last}",
        f"--best-checkpoint={best}",
        f"--early-stopping-patience={patience}",
        "--early-stopping-min-delta=0.0001",
        "--overfit-patience=2",
        "--overfit-min-delta=0.0001",
        f"--learning-rate={learning_rate}",
        "--minimum-learning-rate=0.00001",
        f"--question-corruption-rate={question_corruption_rate}",
    ]
    if initial is not None:
        command.append(f"--init-from-checkpoint={initial}")
    if last.exists():
        if not best.exists():
            raise PipelineBlocked(
                f"{name} has an interrupted run without a best checkpoint; use a new --run-dir"
            )
        command.append(f"--resume={last}")
        print(f"{name}: resuming from the last complete epoch.", flush=True)
    run(command)
    if not model.is_file() or not best.is_file():
        if best.is_file():
            run([str(export_executable), str(best), str(model)])
        else:
            raise PipelineBlocked(f"{name} did not produce its best checkpoint")
    completion.write_text(json.dumps({
        "model_sha256": sha256(model), "best_checkpoint_sha256": sha256(best)
    }, indent=2) + "\n", encoding="utf-8")
    return model, best


def review_template(acceptance_path: Path, phase: str, destination: Path,
                    candidate_model: Path, baseline_model: Path | None) -> None:
    categories = {
        "phase1": {"phase1_denoising"},
        "phase2": {"phase2_mixed"},
        "phase3": {"phase3_basic", "phase3_difficult"},
    }[phase]
    cases: list[str] = []
    for item in load_jsonl_records(acceptance_path):
        if item.get("category") in categories:
            cases.append(item["example_id"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(f"# acceptance_sha256={sha256(acceptance_path)}\n")
        stream.write(f"# candidate_model_sha256={sha256(candidate_model)}\n")
        baseline_hash = sha256(baseline_model) if baseline_model is not None else "none"
        stream.write(f"# baseline_model_sha256={baseline_hash}\n")
        stream.write("# Revise cada resposta no relatorio correspondente; TODO nao e uma decisao valida.\n")
        stream.write("# Fase 1/2: substitua TODO por approved ou rejected.\n")
        stream.write("# Fase 3: phase3_basic = approved/regressed; phase3_difficult = improved/not_improved.\n")
        for case_id in cases:
            stream.write(f"{case_id}\tTODO\n")


def validate_review_manifest(review: Path, acceptance_path: Path,
                              candidate_model: Path,
                              baseline_model: Path | None) -> None:
    expected = {
        "acceptance_sha256": sha256(acceptance_path),
        "candidate_model_sha256": sha256(candidate_model),
        "baseline_model_sha256": sha256(baseline_model) if baseline_model else "none",
    }
    actual: dict[str, str] = {}
    with review.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.startswith("#") or "=" not in line:
                continue
            key, value = line[1:].strip().split("=", 1)
            if key in expected:
                actual[key] = value
    if actual != expected:
        raise PipelineBlocked(
            f"review manifest {review} is stale or missing its integrity headers; "
            "regenerate the template and review the current model"
        )


def approve_stage(phase: str, acceptance_path: Path, model: Path, report: Path,
                  review: Path, accept_executable: Path,
                  baseline_model: Path | None = None) -> None:
    if review.is_file():
        validate_review_manifest(review, acceptance_path, model, baseline_model)
    command = [str(accept_executable), phase, str(acceptance_path),
               str(model), str(report)]
    if baseline_model is not None:
        command.append(str(baseline_model))
    if review.is_file():
        command.append(str(review))
    result = run(command, allow_gate_failure=True)
    if not review.is_file():
        template = review.with_name(review.stem + ".template.tsv")
        review_template(acceptance_path, phase, template, model, baseline_model)
        raise PipelineBlocked(
            f"{phase}: human review required. Fill {template} and save it as {review}."
        )
    if result != 0:
        raise PipelineBlocked(
            f"{phase}: acceptance failed or remains pending; inspect {report} and {review}."
        )


def promote(best: Path, approved: Path) -> Path:
    if not best.is_file():
        raise PipelineBlocked(f"best checkpoint missing: {best}")
    temporary = approved.with_suffix(approved.suffix + ".tmp")
    shutil.copy2(best, temporary)
    os.replace(temporary, approved)
    return approved


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-denoising", type=Path, required=True)
    parser.add_argument("--prepare-replay", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--accept", type=Path, required=True)
    parser.add_argument("--export-checkpoint", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--phase2-dataset", type=Path, required=True)
    parser.add_argument("--phase3-curated-dataset", type=Path, required=True)
    parser.add_argument("--acceptance-dataset", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--phase1-review", type=Path)
    parser.add_argument("--phase2-review", type=Path)
    parser.add_argument("--phase3-review", type=Path)
    args = parser.parse_args()

    try:
        for executable in (args.prepare_denoising, args.prepare_replay, args.train, args.accept, args.export_checkpoint):
            if not executable.is_file():
                raise PipelineBlocked(f"executable not found: {executable}")
        if not PREPARE_SFT.is_file() or not PREPARE_REFINEMENT.is_file():
            raise PipelineBlocked("required G3 dataset preparation scripts are missing")
        for data in (args.corpus, args.phase2_dataset,
                     args.phase3_curated_dataset, args.acceptance_dataset):
            if not data.is_file():
                raise PipelineBlocked(f"dataset/input file not found: {data}")
        for phase in ("phase1", "phase2", "phase3"):
            load_acceptance_cases(args.acceptance_dataset, phase)

        run_dir = args.run_dir.resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
        review_dir = run_dir / "review"
        reviews = {
            "phase1": args.phase1_review or review_dir / "phase1.tsv",
            "phase2": args.phase2_review or review_dir / "phase2.tsv",
            "phase3": args.phase3_review or review_dir / "phase3.tsv",
        }

        validate_holdout_separation(
            args.corpus, args.phase2_dataset,
            args.phase3_curated_dataset, args.acceptance_dataset)

        denoising_dataset = run_dir / "phase1" / "denoising.jsonl"
        denoising_dataset.parent.mkdir(parents=True, exist_ok=True)
        denoising_manifest = denoising_dataset.parent / "denoising-config.json"
        denoising_settings = {
            "corpus_sha256": sha256(args.corpus),
            "variants_per_sentence": 3,
            "seed": args.seed,
            "corruption_rate": 0.25,
        }
        previous_denoising_manifest = (
            json.loads(denoising_manifest.read_text(encoding="utf-8"))
            if denoising_manifest.exists() else None
        )
        if previous_denoising_manifest is not None and previous_denoising_manifest.get("settings") != denoising_settings:
            raise PipelineBlocked("denoising corpus/config changed; use a new --run-dir")
        if denoising_dataset.exists() and previous_denoising_manifest is None:
            raise PipelineBlocked("denoising dataset exists without its config manifest")
        if not denoising_dataset.exists():
            run([str(args.prepare_denoising), str(args.corpus),
                 str(denoising_dataset), "3", str(args.seed), "0.25"])
        denoising_dataset_hash = sha256(denoising_dataset)
        if previous_denoising_manifest is not None and (
            previous_denoising_manifest.get("dataset_sha256") != denoising_dataset_hash
        ):
            raise PipelineBlocked("denoising dataset changed since it was prepared; use a new --run-dir")
        if previous_denoising_manifest is None:
            denoising_manifest.write_text(json.dumps({
                "settings": denoising_settings,
                "dataset_sha256": denoising_dataset_hash,
            }, indent=2) + "\n", encoding="utf-8")
        model1, best1 = train_stage(
            "phase1", denoising_dataset, None, run_dir, args.train, args.export_checkpoint,
            epochs=30, learning_rate=1.0e-3, patience=5,
            question_corruption_rate=0.0, seed=args.seed)
        report1 = run_dir / "phase1" / "acceptance.jsonl"
        approve_stage("phase1", args.acceptance_dataset, model1, report1,
                      reviews["phase1"], args.accept)
        approved1 = promote(best1, run_dir / "phase1" / "phase1.approved.g3ckpt")

        phase2_dir = run_dir / "phase2"
        phase2_dir.mkdir(parents=True, exist_ok=True)
        phase2_training_dataset = phase2_dir / "phase2-reviewed.jsonl"
        phase2_manifest = phase2_dir / "phase2-filter-config.json"
        phase2_filter_settings = {
            "source_sha256": sha256(args.phase2_dataset),
            "policy": "quality=1.0; non-sensitive; review_status approved or absent",
        }
        prior_phase2_manifest = (
            json.loads(phase2_manifest.read_text(encoding="utf-8"))
            if phase2_manifest.exists() else None
        )
        if prior_phase2_manifest is not None and prior_phase2_manifest.get("settings") != phase2_filter_settings:
            raise PipelineBlocked("phase-2 source or review filter changed; use a new --run-dir")
        if phase2_training_dataset.exists() and prior_phase2_manifest is None:
            raise PipelineBlocked("filtered phase-2 dataset exists without its config manifest")
        if not phase2_training_dataset.exists():
            run([sys.executable, str(PREPARE_SFT),
                 str(args.phase2_dataset), str(phase2_training_dataset)])
        phase2_filtered_hash = sha256(phase2_training_dataset)
        if prior_phase2_manifest is not None and prior_phase2_manifest.get("dataset_sha256") != phase2_filtered_hash:
            raise PipelineBlocked("filtered phase-2 dataset changed; use a new --run-dir")
        if prior_phase2_manifest is None:
            phase2_manifest.write_text(json.dumps({
                "settings": phase2_filter_settings,
                "dataset_sha256": phase2_filtered_hash,
            }, indent=2) + "\n", encoding="utf-8")

        model2, best2 = train_stage(
            "phase2", phase2_training_dataset, approved1, run_dir, args.train, args.export_checkpoint,
            epochs=50, learning_rate=5.0e-4, patience=5,
            question_corruption_rate=0.25, seed=args.seed)
        report2 = run_dir / "phase2" / "acceptance.jsonl"
        approve_stage("phase2", args.acceptance_dataset, model2, report2,
                      reviews["phase2"], args.accept)
        approved2 = promote(best2, run_dir / "phase2" / "phase2.approved.g3ckpt")

        replay = run_dir / "phase3" / "phase2-replay.jsonl"
        phase3_dataset = run_dir / "phase3" / "phase3-curated-plus-replay.jsonl"
        phase3_dataset.parent.mkdir(parents=True, exist_ok=True)
        run([str(args.prepare_replay), str(phase2_training_dataset), str(approved2),
             str(replay), "1.0", str(args.seed)])
        run([sys.executable, str(PREPARE_REFINEMENT),
             str(args.phase3_curated_dataset), str(replay), str(phase3_dataset)])

        model3, best3 = train_stage(
            "phase3", phase3_dataset, approved2, run_dir, args.train, args.export_checkpoint,
            epochs=5, learning_rate=1.0e-4, patience=2,
            question_corruption_rate=0.25, seed=args.seed)
        report3 = run_dir / "phase3" / "acceptance.jsonl"
        approve_stage("phase3", args.acceptance_dataset, model3, report3,
                      reviews["phase3"], args.accept, baseline_model=model2)
        approved3 = promote(best3, run_dir / "phase3" / "phase3.approved.g3ckpt")
        print(f"PIPELINE APROVADO. Checkpoint final: {approved3}", flush=True)
        print(f"Modelo final: {model3}", flush=True)
        return 0
    except (OSError, ValueError, PipelineBlocked, subprocess.SubprocessError) as exc:
        print(f"PIPELINE BLOQUEADO: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
