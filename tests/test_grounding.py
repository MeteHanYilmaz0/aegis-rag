import unittest
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.engine import grounding


CONTEXT = ("Çalışma, pilotların uçuş riskini Iowa Mesonet arşivindeki hava verileriyle "
           "değerlendirir. Model, LVEF ölçümlerini ve yedi sinyal listesini kullanır.")


class TestSplitSentences(unittest.TestCase):
    def test_splits_on_terminators(self):
        s = grounding.split_sentences("Bir. İki! Üç? ")
        self.assertEqual(s, ["Bir.", "İki!", "Üç?"])

    def test_empty(self):
        self.assertEqual(grounding.split_sentences("   "), [])


class TestCheckGrounding(unittest.TestCase):
    def test_grounded_sentence_high(self):
        # Bağlamdan neredeyse birebir alınan cümle yüksek örtüşme alır.
        r = grounding.check_grounding("Model, LVEF ölçümlerini ve yedi sinyal listesini kullanır.", CONTEXT)
        self.assertEqual(r["supported_ratio"], 1.0)
        self.assertTrue(r["sentences"][0]["supported"])

    def test_hallucinated_sentence_low(self):
        # Bağlamda hiç geçmeyen bir iddia desteksiz işaretlenir.
        r = grounding.check_grounding("Şirketin geliri 2023'te iki katına çıktı ve borsada yükseldi.", CONTEXT)
        self.assertEqual(r["supported_ratio"], 0.0)
        self.assertEqual(len(r["unsupported"]), 1)

    def test_mixed_ratio(self):
        ans = ("Model LVEF ölçümlerini kullanır. Ayrıca kripto fiyatlarını tahmin eder.")
        r = grounding.check_grounding(ans, CONTEXT)
        self.assertEqual(len(r["sentences"]), 2)
        self.assertGreater(r["supported_ratio"], 0.0)
        self.assertLess(r["supported_ratio"], 1.0)

    def test_empty_answer_ratio_one(self):
        self.assertEqual(grounding.check_grounding("", CONTEXT)["supported_ratio"], 1.0)


class TestFilterUnsupported(unittest.TestCase):
    def test_marks_unsupported(self):
        ans = "Model LVEF ölçümlerini kullanır. Ayrıca kripto fiyatlarını tahmin eder."
        out = grounding.filter_unsupported(ans, CONTEXT, mark=True)
        self.assertIn("⚠", out)
        self.assertIn("LVEF", out)

    def test_drops_unsupported(self):
        ans = "Model LVEF ölçümlerini kullanır. Ayrıca kripto fiyatlarını tahmin eder."
        out = grounding.filter_unsupported(ans, CONTEXT, mark=False)
        self.assertNotIn("kripto", out)
        self.assertIn("LVEF", out)

    def test_all_unsupported_returns_original(self):
        ans = "Tamamen alakasız bir cümle burada."
        self.assertEqual(grounding.filter_unsupported(ans, CONTEXT), ans)


if __name__ == "__main__":
    unittest.main()
