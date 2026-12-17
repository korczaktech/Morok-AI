#!/usr/bin/env python3
"""Create a clean corpus using only explicitly human-approved paraphrases."""
from __future__ import annotations
import argparse, csv, difflib, json, sys, unicodedata
from pathlib import Path

MIN_APPROVED, MAX_APPROVED = 30, 50

def normalize(text: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFC", text).casefold().strip() if ch.isalnum())

def read_manifest(path: Path) -> list[dict]:
    records, ids = [], set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        sid, variants = record.get("source_id"), record.get("variants")
        if not isinstance(sid, str) or not sid or sid in ids:
            raise ValueError(f"source_id inválido/duplicado na linha {line_no}")
        if not isinstance(record.get("source_text"), str) or not record["source_text"].strip():
            raise ValueError(f"source_text inválido na linha {line_no}")
        if not isinstance(variants, list) or not MIN_APPROVED <= len(variants) <= MAX_APPROVED:
            raise ValueError(f"esperadas de 30 a 50 candidatas na linha {line_no}")
        ids.add(sid)
        records.append(record)
    if not records:
        raise ValueError("manifesto vazio")
    return records

def read_decisions(path: Path) -> dict:
    decisions = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"source_id", "variant_id", "decision", "text"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("TSV precisa de source_id, variant_id, decision e text")
        for line_no, row in enumerate(reader, 2):
            key = (row["source_id"], row["variant_id"])
            if key in decisions:
                raise ValueError(f"decisão duplicada na linha {line_no}")
            decision = row["decision"].strip().lower()
            if decision not in {"approved", "rejected"}:
                raise ValueError(f"decisão pendente/inválida na linha {line_no}")
            decisions[key] = (decision, row["text"])
    return decisions

def promote(manifest: Path, review: Path, output: Path) -> tuple[int, int]:
    records, decisions = read_manifest(manifest), read_decisions(review)
    expected, accepted, seen = set(), [], set()
    total_approved = 0
    for record in records:
        sid = record["source_id"]
        source = unicodedata.normalize("NFC", record["source_text"]).strip()
        source_key = normalize(source)
        if not source_key or source_key in seen:
            raise ValueError(f"frase original vazia/duplicada: {sid}")
        seen.add(source_key)
        accepted.append(source)
        count = 0
        group_seen = [source_key]
        for item in record["variants"]:
            vid, text = item.get("variant_id"), item.get("text")
            if not isinstance(vid, str) or not isinstance(text, str):
                raise ValueError(f"variação malformada: {sid}")
            key = (sid, vid)
            expected.add(key)
            if key not in decisions:
                raise ValueError(f"falta revisão para {vid}")
            decision, reviewed_text = decisions[key]
            if unicodedata.normalize("NFC", reviewed_text).strip() != unicodedata.normalize("NFC", text).strip():
                raise ValueError(f"texto alterado após geração: {vid}")
            if decision == "rejected":
                continue
            candidate = unicodedata.normalize("NFC", text).strip()
            candidate_key = normalize(candidate)
            too_similar = any(
                difflib.SequenceMatcher(None, candidate_key, prior, autojunk=False).ratio() >= 0.98
                for prior in group_seen
            )
            if not candidate_key or candidate_key in seen or too_similar:
                raise ValueError(f"paráfrase aprovada vazia, duplicada ou quase idêntica: {vid}")
            seen.add(candidate_key)
            group_seen.append(candidate_key)
            accepted.append(candidate)
            count += 1
            total_approved += 1
        if not MIN_APPROVED <= count <= MAX_APPROVED:
            raise ValueError(f"{sid}: {count} aprovadas; exigidas de 30 a 50 por frase")
    extra = set(decisions) - expected
    if extra:
        raise ValueError(f"TSV contém {len(extra)} decisões sem candidato ({len(extra)})")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"não sobrescrevo corpus existente: {output}")
    temp = output.with_suffix(output.suffix + ".tmp")
    temp.write_text("\n".join(accepted) + "\n", encoding="utf-8", newline="\n")
    temp.replace(output)
    return len(records), total_approved

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("review_tsv", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.resolve() in {args.manifest.resolve(), args.review_tsv.resolve()}:
        parser.error("o corpus aprovado deve ser um arquivo novo")
    sources, approved = promote(args.manifest, args.review_tsv, args.output)
    print("Corpus aprovado criado.")
    print(f"Frases originais: {sources}")
    print(f"Paráfrases aprovadas: {approved}")
    print(f"Total de frases: {sources + approved}")
    print(f"Arquivo: {args.output}")
    return 0

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERRO: {exc}", file=sys.stderr)
        raise SystemExit(1)
