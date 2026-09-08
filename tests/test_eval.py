import unittest
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.eval import metrics, datasets


class TestMetrics(unittest.TestCase):
    def test_normalize_turkish_and_punct(self):
        self.assertEqual(metrics.normalize_text("Uçuş, riski!"), "ucus riski")
        self.assertEqual(metrics.normalize_text("The Answer."), "answer")

    def test_exact_and_contains(self):
        self.assertEqual(metrics.exact_match("Yes", ["yes"]), 1.0)
        self.assertEqual(metrics.exact_match("Yes it is", ["yes"]), 0.0)
        self.assertEqual(metrics.contains_match("The answer is yes indeed", ["yes"]), 1.0)

    def test_token_f1_partial(self):
        f1 = metrics.token_f1("the revenue grew by ten percent", ["revenue grew ten percent"])
        self.assertGreater(f1, 0.7)
        self.assertEqual(metrics.token_f1("completely unrelated text", ["revenue grew"]), 0.0)

    def test_token_f1_takes_best_gold(self):
        self.assertEqual(metrics.token_f1("yes", ["no", "yes"]), 1.0)

    def test_score_and_aggregate(self):
        s1 = metrics.score_answer("revenue grew ten percent", ["revenue grew ten percent"])
        s2 = metrics.score_answer("wrong", ["revenue grew"])
        agg = metrics.aggregate([s1, s2])
        self.assertEqual(agg["n"], 2)
        self.assertEqual(agg["em"], 50.0)          # 1 birebir, 1 değil
        self.assertGreater(agg["f1"], 0.0)

    def test_empty_golds(self):
        self.assertEqual(metrics.score_answer("x", [])["f1"], 0.0)

    def test_percentile(self):
        self.assertEqual(metrics.percentile([1, 2, 3, 4], 50), 3)
        self.assertEqual(metrics.percentile([], 95), 0.0)


class TestEvidenceRecall(unittest.TestCase):
    CTX = ("--- Pasaj (Method) ---\nWe evaluate flight risk using the Iowa Mesonet weather archive "
           "and seven signal features.\n\n--- Pasaj (Data) ---\nThe dataset spans 2015 to 2021.")

    def test_verbatim_evidence_hits(self):
        self.assertTrue(metrics.evidence_hit(
            "We evaluate flight risk using the Iowa Mesonet weather archive", self.CTX))

    def test_unrelated_evidence_misses(self):
        self.assertFalse(metrics.evidence_hit(
            "Quarterly revenue increased by twelve percent year over year.", self.CTX))

    def test_recall_fraction(self):
        r = metrics.evidence_recall(self.CTX, [
            "The dataset spans 2015 to 2021.",                       # var
            "Quarterly revenue increased by twelve percent.",        # yok
        ])
        self.assertEqual(r, 0.5)

    def test_recall_empty_evidence_is_zero(self):
        self.assertEqual(metrics.evidence_recall(self.CTX, []), 0.0)

    def test_threshold_override(self):
        # Yarısı geçen bir kanıt: eşik 0.9'da miss, 0.3'te hit.
        half = "We evaluate flight risk using the Iowa Mesonet weather archive and nothing else at all here"
        self.assertFalse(metrics.evidence_hit(half, self.CTX, threshold=0.9))
        self.assertTrue(metrics.evidence_hit(half, self.CTX, threshold=0.3))


class TestFinanceBenchLoader(unittest.TestCase):
    def test_load(self):
        rows = [
            {"financebench_id": "fb1", "doc_name": "ACME_2022_10K", "question": "What was revenue?",
             "answer": "$1,577 million", "evidence": [{"evidence_text": "Revenue was $1,577 million"}]},
            {"doc_name": "X", "question": "", "answer": "skip"},   # boş soru → atlanır
        ]
        recs = datasets.load_financebench(rows)
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].doc_key, "ACME_2022_10K")
        self.assertEqual(recs[0].gold_answers, ["$1,577 million"])
        self.assertIn("Revenue was $1,577 million", recs[0].evidence)


class TestQasperLoader(unittest.TestCase):
    def _data(self):
        return {
            "paper1": {
                "title": "A Structural RAG",
                "abstract": "We propose a dual-pipeline system.",
                "full_text": [
                    {"section_name": "Introduction", "paragraphs": ["RAG ignores hierarchy.", "We fix it."]},
                    {"section_name": "Method", "paragraphs": ["We build a tree."]},
                ],
                "qas": [
                    {"question": "What does the system use?",
                     "answers": [{"answer": {"free_form_answer": "a dual pipeline", "evidence": ["dual-pipeline"]}}]},
                    {"question": "Is it local?",
                     "answers": [{"answer": {"yes_no": True, "extractive_spans": [], "evidence": []}}]},
                    {"question": "Unanswerable one?",
                     "answers": [{"answer": {"unanswerable": True, "evidence": []}}]},
                ],
            }
        }

    def test_load_records(self):
        recs = datasets.load_qasper(self._data())
        self.assertEqual(len(recs), 3)
        by_q = {r.question: r for r in recs}
        self.assertEqual(by_q["What does the system use?"].gold_answers, ["a dual pipeline"])
        self.assertEqual(by_q["Is it local?"].gold_answers, ["Yes"])
        self.assertTrue(by_q["Unanswerable one?"].unanswerable)

    def test_paper_markdown(self):
        md = datasets.qasper_paper_markdown(self._data()["paper1"])
        self.assertIn("# A Structural RAG", md)
        self.assertIn("## Abstract", md)
        self.assertIn("## Introduction", md)
        self.assertIn("We build a tree.", md)

    def test_paper_markdown_nested_sections(self):
        # " ::: " ayraçları iç içe başlığa çevrilir; tekrar eden üst parça bir kez yazılır.
        paper = {
            "title": "T",
            "abstract": "A.",
            "full_text": [
                {"section_name": "Experiments", "paragraphs": ["p0"]},
                {"section_name": "Experiments ::: Setup", "paragraphs": ["p1"]},
                {"section_name": "Experiments ::: Setup ::: Datasets", "paragraphs": ["p2"]},
                {"section_name": "Experiments ::: Results", "paragraphs": ["p3"]},
                {"section_name": "Conclusion", "paragraphs": ["p4"]},
            ],
        }
        md = datasets.qasper_paper_markdown(paper)
        lines = [l for l in md.split("\n") if l.startswith("#")]
        self.assertEqual(lines, [
            "# T", "## Abstract",
            "## Experiments", "### Setup", "#### Datasets", "### Results",
            "## Conclusion",
        ])
        self.assertIn("p2", md)

    def test_paper_markdown_orphan_subsection_gets_parent(self):
        # Üst bölüm hiç görünmeden alt-bölüm gelirse ebeveyn başlığı üretilir (ağaç kopmasın).
        paper = {"full_text": [{"section_name": "Method ::: Model", "paragraphs": ["x"]}]}
        md = datasets.qasper_paper_markdown(paper)
        self.assertIn("## Method", md)
        self.assertIn("### Model", md)


class TestToGoldenSet(unittest.TestCase):
    def test_conversion_and_skip(self):
        recs = [
            datasets.Record("qasper", "paper1", "Q1?", gold_answers=["a"]),
            datasets.Record("qasper", "paper2", "Q2?", gold_answers=["b"]),   # eşlemede yok → atla
            datasets.Record("qasper", "paper1", "Q3?", unanswerable=True),
        ]
        gs = datasets.to_golden_set(recs, {"paper1": 7})
        self.assertEqual(len(gs), 1)                          # paper2 atlandı, unanswerable atlandı
        self.assertEqual(gs[0], {"dataset": "qasper", "document_id": 7,
                                 "query": "Q1?", "expect_any": ["a"]})

    def test_include_unanswerable(self):
        recs = [datasets.Record("qasper", "p", "Q?", unanswerable=True)]
        gs = datasets.to_golden_set(recs, {"p": 1}, include_unanswerable=True)
        self.assertEqual(gs[0]["unanswerable"], True)
        self.assertEqual(gs[0]["expect_any"], [])

    def test_index_records_dedupes_and_maps(self):
        recs = [datasets.Record("qasper", "p1", "Q1?"), datasets.Record("qasper", "p1", "Q2?"),
                datasets.Record("qasper", "p2", "Q3?")]
        calls = []
        def source(key):
            return {"markdown": f"md-{key}"} if key == "p1" else None   # p2 kaynağı yok → atla
        def indexer(key, kind, payload):
            calls.append((key, kind, payload)); return 100 + len(calls)
        m = datasets.index_records(recs, source, indexer)
        self.assertEqual(m, {"p1": 101})
        self.assertEqual(len(calls), 1)                        # p1 tek kez indekslendi (dedupe)


if __name__ == "__main__":
    unittest.main()
