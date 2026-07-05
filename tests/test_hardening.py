import unittest
import os
import sys
import inspect

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.backend import main
from src import config


class TestFilenameSanitize(unittest.TestCase):
    def test_strips_directory_traversal(self):
        for bad in ["../../etc/passwd", r"..\..\windows\system32\x.pdf",
                    "/abs/path/report.pdf", r"C:\Users\x\gizli.pdf"]:
            safe = main._sanitize_display_name(bad)
            self.assertNotIn("/", safe)
            self.assertNotIn("\\", safe)
            self.assertNotIn("..", safe)

    def test_keeps_readable_basename_and_ext(self):
        self.assertEqual(main._sanitize_display_name("Uçuş Raporu.pdf").endswith(".pdf"), True)
        # boş / yalnız-nokta adlar güvenli bir gövdeye düşer
        self.assertEqual(main._sanitize_display_name(""), "belge")
        self.assertEqual(main._sanitize_display_name("..."), "belge")

    def test_stored_name_has_uuid_prefix_shape(self):
        # upload endpoint stored_name'i "hex_gorunenad" olarak kurar; sanitize edilen ad
        # ayraç içermediği için birleşim güvenli.
        safe = main._sanitize_display_name("../x.pdf")
        self.assertTrue(safe.endswith("x.pdf"))


class TestUploadStatusTTL(unittest.TestCase):
    def setUp(self):
        self._backup = dict(main.UPLOAD_STATUS)
        main.UPLOAD_STATUS.clear()

    def tearDown(self):
        main.UPLOAD_STATUS.clear()
        main.UPLOAD_STATUS.update(self._backup)

    def test_prune_removes_only_expired_finished(self):
        now = 1000.0
        main.UPLOAD_STATUS["a"] = {"status": "completed", "_finished_at": now - 5000}  # eski
        main.UPLOAD_STATUS["b"] = {"status": "completed", "_finished_at": now - 10}     # taze
        main.UPLOAD_STATUS["c"] = {"status": "processing"}                              # bitmemiş
        main._prune_upload_status(now=now, ttl=3600)
        self.assertNotIn("a", main.UPLOAD_STATUS)
        self.assertIn("b", main.UPLOAD_STATUS)
        self.assertIn("c", main.UPLOAD_STATUS)


class TestProviderAwareGate(unittest.TestCase):
    def _swap_provider(self, value):
        self._orig = config.LLM_PROVIDER
        config.LLM_PROVIDER = value

    def tearDown(self):
        if hasattr(self, "_orig"):
            config.LLM_PROVIDER = self._orig

    def test_openai_compat_gate_true_without_network(self):
        # Ağ yok; openai_compat sağlayıcıda kapı atlanmalı (True) — Ollama'ya bakılmaz.
        self._swap_provider("openai_compat")
        self.assertTrue(main.check_ollama_status())

    def test_health_reports_provider(self):
        self._swap_provider("openai_compat")
        h = main.health_check()
        self.assertEqual(h["llm_provider"], "openai_compat")
        self.assertTrue(h["ollama_connected"])          # erişilebilir kabul
        self.assertIn(config.LLM_MODEL, h["available_models"])


class TestCorsConfig(unittest.TestCase):
    def test_default_origins_are_local_ui(self):
        # Modül-yükleme değeri: yalnız yerel UI origin'leri (wildcard değil).
        self.assertNotEqual(main._cors_origins, ["*"])
        self.assertTrue(any("8501" in o for o in main._cors_origins))


class TestConcurrencyShape(unittest.TestCase):
    def test_query_endpoints_sync_for_threadpool(self):
        # Sync `def` endpoint'ler FastAPI tarafından thread havuzunda koşar → 2 eşzamanlı
        # sorgu birbirini bloklamaz (yavaş kısım LLM çağrıları paraleldir).
        self.assertFalse(inspect.iscoroutinefunction(main.query_aegis))
        self.assertFalse(inspect.iscoroutinefunction(main.query_aegis_stream))

    def test_upload_is_async_nonblocking(self):
        # Upload async: `await file.read()` ile event loop bloklanmaz (eski sync copy düzeltildi).
        self.assertTrue(inspect.iscoroutinefunction(main.upload_document))


if __name__ == "__main__":
    unittest.main()
