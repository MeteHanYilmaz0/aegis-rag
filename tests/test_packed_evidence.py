import json
import unittest
from pathlib import Path

from src.engine.packing import pack_flat
from src.eval.datasets import Record, to_golden_set
from src.eval.packed_evidence import evaluate


FIXTURE = Path(__file__).parent / "fixtures" / "flat_evidence.json"


class PackedEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.snapshot = json.loads(FIXTURE.read_text(encoding="utf-8"))
        self.case = self.snapshot["cases"][0]

    def first(self):
        return evaluate(self.snapshot)["cases"][0]

    def test_fixture(self):
        report = evaluate(self.snapshot)
        self.assertEqual([c["any_label"] for c in report["cases"]],
                         ["hit", "miss", "unresolved", "no_labels"])
        self.assertEqual(report["label_counts"],
                         {"hit": 1, "miss": 1, "ambiguous_span": 1, "unmapped_span": 1})
        self.assertEqual(self.first()["labels"], [{"status": "hit", "start": 0, "end": 10}])

    def test_real_flat_block_and_exact_budget(self):
        hit = self.case["ranked"][0]
        hit["metadata"].update(path="Bölüm", start_page=5)
        packed, used = pack_flat([hit], 12, 1)
        self.assertEqual(packed[0].block, "--- Pasaj #1 (Bölüm, s.5) ---\nKıyı mavi.")
        self.assertEqual(packed[0].body, "Kıyı mavi.")
        self.assertEqual(used, 10)
        self.assertEqual(pack_flat([hit], used, 1), (packed, used))
        self.assertEqual(pack_flat([hit], used - 1, 1), ([], 0))

    def test_rank_limit_and_boundary(self):
        self.snapshot["budget"] = 8
        self.assertEqual(self.first()["any_label"], "miss")
        self.snapshot.update(budget=100, passage_limit=0)
        self.assertEqual(self.first()["packed_passages"], 0)

    def test_no_credit_for_citation_answer_or_cross_block_join(self):
        self.snapshot.update(budget=100, passage_limit=4)
        self.case["golden"]["expect_any"] = ["Kıyı mavi."]
        self.case["ranked"] = [
            {"content": s, "metadata": {"document_id": 7, "path": "Kıyı mavi."}}
            for s in ("Kıyı ", "mavi.")]
        self.assertEqual(self.first()["any_label"], "miss")

    def test_missing_or_ambiguous_is_not_a_miss(self):
        self.snapshot["sources"][0]["text"] += " aaaa"
        self.case["golden"]["evidence_labels"]["spans"] = ["aaa", "", "yok"]
        row = self.first()
        self.assertEqual([x["status"] for x in row["labels"]],
                         ["ambiguous_span", "missing_label", "unmapped_span"])
        self.assertEqual(row["any_label"], "unresolved")
        self.case["golden"]["evidence_labels"]["doc_key"] = "unknown"
        self.assertEqual(self.first()["labels"][0]["status"], "unmapped_source")

    def test_provenance_mismatch_is_rejected(self):
        self.case["golden"]["document_id"] = 8
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.first()
        self.case["golden"]["document_id"] = 7
        self.case["ranked"][0]["content"] = "absent"
        with self.assertRaisesRegex(ValueError, "not verbatim"):
            self.first()

    def test_golden_conversion_preserves_independent_labels(self):
        r = Record("demo", "coast", "Q?", ["not in any passage"],
                   evidence=["Sis indi.", "Kıyı mavi."])
        self.case["golden"], = to_golden_set([r], {"coast": 7})
        row = self.first()
        self.assertEqual([x["status"] for x in row["labels"]], ["ambiguous_span", "hit"])
        self.assertEqual(row["any_label"], "hit")
        self.assertNotIn("expect_any", row)


if __name__ == "__main__":
    unittest.main()
