#!/usr/bin/env python3
"""Offline tests for G3 semantic paraphrase generation and human promotion."""
from __future__ import annotations
import csv, json, tempfile, unittest
from pathlib import Path
from expand_linguistic_variants import near_duplicate, normalize, read_sources
from promote_linguistic_variants import promote

class LinguisticAugmentationTests(unittest.TestCase):
    def test_normalization_removes_case_and_punctuation(self):
        self.assertEqual(normalize("Olá, MUNDO!"), normalize("olá mundo"))

    def test_near_duplicate_detector_flags_tiny_rewording(self):
        a = normalize("O produto está disponível para compra.")
        b = normalize("O produto está disponível para a compra.")
        self.assertTrue(near_duplicate(b, [a]))

    def test_source_reader_deduplicates_and_preserves_nfc(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "source.txt"
            path.write_text("Olá, mundo!\nolá mundo\nTudo bem?\n", encoding="utf-8")
            self.assertEqual(read_sources(path), ["Olá, mundo!", "Tudo bem?"])

    def test_source_reader_splits_multiple_sentences_on_one_line(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "source.txt"
            path.write_text("Primeira frase. Segunda frase! Terceira frase?\\n", encoding="utf-8")
            self.assertEqual(read_sources(path), ["Primeira frase.", "Segunda frase!", "Terceira frase?"])

    def make_fixture(self, root: Path, approved: int = 40, omit_last: bool = False):
        manifest, review = root / "manifest.jsonl", root / "review.tsv"
        variants = [
            {"variant_id": f"s1-{i:02d}", "text": f"Forma alternativa número {i} para esta frase.", "style": "cotidiano"}
            for i in range(1, 41)
        ]
        manifest.write_text(json.dumps({
            "source_id": "s1", "source_text": "Esta é a frase original.", "variants": variants
        }, ensure_ascii=False) + "\n", encoding="utf-8")
        with review.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow(["source_id", "variant_id", "decision", "text"])
            rows = variants[:-1] if omit_last else variants
            for index, item in enumerate(rows):
                decision = "approved" if index < approved else "rejected"
                writer.writerow(["s1", item["variant_id"], decision, item["text"]])
        return manifest, review

    def test_promotes_40_human_approved_variants(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest, review = self.make_fixture(root)
            output = root / "approved.txt"
            self.assertEqual(promote(manifest, review, output), (1, 40))
            self.assertEqual(len(output.read_text(encoding="utf-8").splitlines()), 41)

    def test_rejects_missing_human_decision(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest, review = self.make_fixture(root, omit_last=True)
            with self.assertRaisesRegex(ValueError, "falta revisão"):
                promote(manifest, review, root / "approved.txt")

    def test_requires_at_least_30_approved_variants(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest, review = self.make_fixture(root, approved=29)
            with self.assertRaisesRegex(ValueError, "29 aprovadas"):
                promote(manifest, review, root / "approved.txt")

    def test_rejects_output_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest, review = self.make_fixture(root)
            output = root / "approved.txt"
            output.write_text("preserve", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                promote(manifest, review, output)

if __name__ == "__main__":
    unittest.main()
