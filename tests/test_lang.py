import unittest
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src import config
from src.engine import prompts
from src.backend import main


class TestDetectLang(unittest.TestCase):
    def test_turkish_diacritics(self):
        self.assertEqual(prompts.detect_lang("Uçuş riski nedir?"), "tr")

    def test_turkish_stopwords_no_diacritics(self):
        self.assertEqual(prompts.detect_lang("bu belge ne anlatir"), "tr")

    def test_english(self):
        self.assertEqual(prompts.detect_lang("What is the flight risk in this document?"), "en")

    def test_ambiguous_defaults_tr(self):
        self.assertEqual(prompts.detect_lang("LVEF 2024"), "tr")


class TestResolveLang(unittest.TestCase):
    def tearDown(self):
        config.LANG = "auto"

    def test_config_override_forces(self):
        config.LANG = "en"
        self.assertEqual(prompts.resolve_lang("tamamen türkçe soru"), "en")
        config.LANG = "tr"
        self.assertEqual(prompts.resolve_lang("fully english question the what"), "tr")

    def test_auto_detects(self):
        config.LANG = "auto"
        self.assertEqual(prompts.resolve_lang("What does the report say?"), "en")
        self.assertEqual(prompts.resolve_lang("Rapor ne diyor?"), "tr")


class TestPromptTemplates(unittest.TestCase):
    def test_synthesis_language(self):
        self.assertIn("Türkçe", prompts.synthesis("s", "c", "tr"))
        self.assertIn("in English", prompts.synthesis("q", "c", "en"))

    def test_descent_language(self):
        self.assertIn("YÖNERGELER", prompts.descent("s", "t", "tr"))
        self.assertIn("INSTRUCTIONS", prompts.descent("q", "t", "en"))

    def test_condense_and_selection_language(self):
        self.assertIn("BAĞIMSIZ SORU", prompts.condense("s", "c", "tr"))
        self.assertIn("STANDALONE QUESTION", prompts.condense("q", "c", "en"))
        self.assertIn("BELGELER", prompts.doc_selection("s", "d", "tr"))
        self.assertIn("DOCUMENTS", prompts.doc_selection("q", "d", "en"))


class TestMainIntegration(unittest.TestCase):
    def tearDown(self):
        config.LANG = "auto"

    def test_synthesis_prompt_follows_config(self):
        config.LANG = "en"
        self.assertIn("in English", main._synthesis_prompt("soru", "ctx"))

    def test_descent_prompt_english_labels(self):
        config.LANG = "en"
        frontier = [{"id": 1, "heading": "Methods", "is_leaf": 0, "summary": "how"},
                    {"id": 2, "heading": "Results", "is_leaf": 1, "summary": "what"}]
        p = main._descent_prompt("What is the method?", frontier, {1: 0.8})
        self.assertIn("has subsections", p)   # is_leaf=0 → EN etiketi
        self.assertIn("leaf", p)
        self.assertIn("INSTRUCTIONS", p)
        self.assertIn("match", p)             # ısı etiketi EN

    def test_extractive_answer_localized(self):
        en_block = "--- Passage (Introduction) ---\nThe study evaluates flight risk over the years."
        self.assertIn("No LLM answer", main._extractive_answer([en_block]))
        tr_block = "--- Pasaj (Giriş) ---\nÇalışma uçuş riskini değerlendirir."
        self.assertIn("LLM yanıtı üretilemedi", main._extractive_answer([tr_block]))


if __name__ == "__main__":
    unittest.main()
