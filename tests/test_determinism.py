"""
Benchmark tekrar-üretilebilirliği (paper önkoşulu): sentez dahil TÜM LLM çağrıları
deterministik sıcaklıkla gitmeli. Aksi halde EM/F1 koşudan koşuya oynar ve ablation
Δ'sı sinyal değil gürültü olur.
"""
import asyncio
import unittest
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src import config
from src.contracts.llm import OllamaLLM, OpenAICompatLLM
from src.backend import main
from tests.test_multidoc import FakeDB


class TestAdapterCarriesTemperature(unittest.TestCase):
    def test_ollama_payload_sets_temperature(self):
        p = OllamaLLM(model="m")._payload("x", 0.0, False, False)
        self.assertEqual(p["options"]["temperature"], 0.0)

    def test_ollama_stream_payload_sets_temperature(self):
        # Akış yolunda da sıcaklık taşınmalı (eskiden None sabitlenmişti = model varsayılanı).
        p = OllamaLLM(model="m")._payload("x", 0.0, False, True)
        self.assertEqual(p["options"]["temperature"], 0.0)
        self.assertTrue(p["stream"])

    def test_openai_compat_body_sets_temperature(self):
        b = OpenAICompatLLM(model="m", base_url="http://x/v1")._body("x", 0.0, False, True)
        self.assertEqual(b["temperature"], 0.0)

    def test_none_temperature_omits_option(self):
        # Geriye uyum: açıkça verilmezse adaptör seçeneği hiç göndermez.
        self.assertNotIn("options", OllamaLLM(model="m")._payload("x", None, False, False))


class TestSynthesisUsesConfiguredTemperature(unittest.TestCase):
    """Sentez çağrısı config.SYNTHESIS_TEMPERATURE ile gitmeli (varsayılan 0.0)."""

    def setUp(self):
        self._orig_db, self._orig_llm = main.db_manager, main.get_llm
        self._orig_gate = main.check_ollama_status
        main.db_manager = FakeDB()
        main.check_ollama_status = lambda: True
        self.seen = {}

        class RecordingLLM:
            def generate(_s, prompt, temperature=None, json_mode=False):
                self.seen["temperature"] = temperature
                return "cevap"

            def generate_stream(_s, prompt, temperature=None):
                self.seen["stream_temperature"] = temperature
                yield "cevap"

        main.get_llm = lambda m=None: RecordingLLM()

    def tearDown(self):
        main.db_manager, main.get_llm = self._orig_db, self._orig_llm
        main.check_ollama_status = self._orig_gate

    def test_json_endpoint_is_deterministic(self):
        main.query_aegis(main.QueryRequest(document_id=1, query="elma nedir"))
        self.assertEqual(self.seen["temperature"], config.SYNTHESIS_TEMPERATURE)

    def test_stream_endpoint_is_deterministic(self):
        resp = main.query_aegis_stream(main.QueryRequest(document_id=1, query="elma nedir"))

        # Starlette sync üreticiyi async'e sarar; çağrının gerçekleşmesi için tüketmek gerekir.
        async def _consume(it):
            return [chunk async for chunk in it]

        asyncio.run(_consume(resp.body_iterator))
        self.assertEqual(self.seen["stream_temperature"], config.SYNTHESIS_TEMPERATURE)

    def test_default_is_zero(self):
        self.assertEqual(config.SYNTHESIS_TEMPERATURE, 0.0)


if __name__ == "__main__":
    unittest.main()
