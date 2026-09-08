import unittest
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.backend import main
from src import config
from tests.test_multidoc import FakeDB, FakeLLM


class TestAblationFlags(unittest.TestCase):
    def test_chain_is_monotonic(self):
        """Zincirde ilerledikçe mekanizmalar yalnızca AÇILIR (hiçbiri geri kapanmaz)."""
        prev = None
        for mode in main.ABLATION_CHAIN[1:]:          # flat_rag çekirdeğe hiç girmez
            f = main._ablation_flags(mode)
            if prev is not None:
                for k, v in prev.items():
                    if v:
                        self.assertTrue(f[k], f"{mode}: {k} geri kapanmış")
            prev = f

    def test_tree_only_has_no_vector_scope(self):
        f = main._ablation_flags("tree_only")
        self.assertFalse(f["heat_hints"])
        self.assertFalse(f["dual_scope"])
        self.assertFalse(f["heat_prop"])
        self.assertFalse(f["abstract"])

    def test_dual_adds_heat(self):
        f = main._ablation_flags("dual")
        self.assertTrue(f["heat_hints"])
        self.assertTrue(f["dual_scope"])
        self.assertFalse(f["heat_prop"])

    def test_heat_prop_adds_propagation_only(self):
        f = main._ablation_flags("heat_prop")
        self.assertTrue(f["heat_prop"])
        self.assertFalse(f["abstract"])

    def test_none_is_full_system(self):
        self.assertTrue(all(main._ablation_flags("none").values()))
        self.assertTrue(all(main._ablation_flags(None).values()))   # varsayılan = tam sistem


class TestGathererHonoursAblation(unittest.TestCase):
    """Çekirdek (`_gather_doc_context`) kademe bayraklarına gerçekten uyuyor mu."""

    def setUp(self):
        self._orig_db, self._orig_llm = main.db_manager, main.get_llm
        self.db = FakeDB()
        main.db_manager = self.db
        main.get_llm = lambda m=None: FakeLLM([])

    def tearDown(self):
        main.db_manager, main.get_llm = self._orig_db, self._orig_llm

    def _gather(self, ablation):
        trace = []
        return main._gather_doc_context(1, "elma nedir", "m", [0.1, 0.2, 0.3],
                                        4000, trace, ablation=ablation), trace

    def test_tree_only_excludes_heat_from_scope(self):
        # Küçük ağaçta descent atlanır → yapısal hedef yok; tree_only'de ısı kapsamı da
        # kapalı olduğundan kapsam boş kalır ve global fallback'e düşülür.
        doc, trace = self._gather("tree_only")
        self.assertTrue(doc["has_nodes"])
        self.assertTrue(any("Global ChromaDB" in t for t in trace))

    def test_full_system_uses_heat_scope(self):
        # Tam sistemde ısı-zirvesi kapsama girer → kapsam-içi arama çalışır (global fallback yok).
        doc, trace = self._gather("none")
        self.assertTrue(any("Kapsam-içi arama" in t for t in trace))
        self.assertFalse(any("Global ChromaDB" in t for t in trace))

    def test_dual_also_uses_heat_scope(self):
        _doc, trace = self._gather("dual")
        self.assertTrue(any("Kapsam-içi arama" in t for t in trace))

    def test_all_stages_return_context(self):
        # Hiçbir kademe boş bağlamla dönmemeli (fallback merdiveni her zaman devrede).
        for mode in ["tree_only", "dual", "heat_prop", "none"]:
            doc, _ = self._gather(mode)
            self.assertTrue(doc["blocks"], f"{mode}: bağlam boş")


class TestBuildQueryContextAblationMeta(unittest.TestCase):
    def setUp(self):
        self._orig_db, self._orig_llm = main.db_manager, main.get_llm
        main.db_manager = FakeDB()
        main.get_llm = lambda m=None: FakeLLM([])

    def tearDown(self):
        main.db_manager, main.get_llm = self._orig_db, self._orig_llm

    def test_meta_reports_stage(self):
        _qa, meta, _ex = main._build_query_context(1, "elma nedir", "m", ablation="dual")
        self.assertEqual(meta["ablation"], "dual")
        self.assertIn("ablation: dual", meta["execution_policy"])

    def test_full_system_meta_clean(self):
        _qa, meta, _ex = main._build_query_context(1, "elma nedir", "m")
        self.assertEqual(meta["ablation"], "none")
        self.assertNotIn("ablation:", meta["execution_policy"])

    def test_flat_rag_still_works(self):
        _qa, meta, _ex = main._build_query_context(1, "elma nedir", "m", ablation="flat_rag")
        self.assertEqual(meta["execution_policy"], "Flat RAG (ablation)")


class TestDescentRanFlag(unittest.TestCase):
    """Her yanıt descent'in gerçekten koşup koşmadığını söylemeli (benchmark kapsama kolonu)."""

    def setUp(self):
        self._orig_db, self._orig_llm = main.db_manager, main.get_llm
        self._orig_min = config.DESCENT_MIN_NODES
        main.db_manager = FakeDB()
        main.get_llm = lambda m=None: FakeLLM(['{"select": [2], "descend": [], "confidence": "HIGH"}'])

    def tearDown(self):
        main.db_manager, main.get_llm = self._orig_db, self._orig_llm
        config.DESCENT_MIN_NODES = self._orig_min

    def test_small_tree_default_threshold_skips(self):
        config.DESCENT_MIN_NODES = 25              # FakeDB belgesi 2 düğüm → atlanır
        _qa, meta, _ex = main._build_query_context(1, "elma nedir", "m")
        self.assertFalse(meta["descent_ran"])

    def test_threshold_zero_forces_descent(self):
        config.DESCENT_MIN_NODES = 0               # benchmark ayarı: her belgede descent
        _qa, meta, _ex = main._build_query_context(1, "elma nedir", "m")
        self.assertTrue(meta["descent_ran"])

    def test_flat_rag_never_runs_descent(self):
        config.DESCENT_MIN_NODES = 0
        _qa, meta, _ex = main._build_query_context(1, "elma nedir", "m", ablation="flat_rag")
        self.assertFalse(meta["descent_ran"])

    def test_multi_doc_reports_any(self):
        # ANY semantiği: belge 1 (2 düğüm) eşik altı → descent atlanır; belge 2'ye üçüncü bir
        # düğüm eklenir (3 düğüm) → eşik 3 ile yalnız belge 2 descent koşar. Sonuç True olmalı.
        # (Kod `and` kullansaydı bu test False verirdi → any/all ayrımı gerçekten doğrulanıyor.)
        db = FakeDB()
        db.nodes[2].append({"id": 3, "heading": "Armut Ek", "level": 2, "parent_id": 1,
                            "path": "Armut Bölümü > Armut Ek", "is_leaf": 1,
                            "summary": "armut ek", "content": "armut ekstra bilgi"})
        main.db_manager = db
        config.DESCENT_MIN_NODES = 3
        llm = FakeLLM(['{"documents": [1, 2]}',
                       '{"select": [2], "descend": [], "confidence": "HIGH"}'])
        main.get_llm = lambda m=None: llm          # TEK örnek: yanıt kuyruğu sırayla tüketilir
        _qa, meta, _ex = main._build_multi_doc_context([1, 2], "elma ve armut", "m")
        self.assertTrue(meta["descent_ran"])

    def test_multi_doc_reports_false_when_none_ran(self):
        # Kontrol: iki belge de eşik altı → hiçbirinde descent koşmaz → False.
        config.DESCENT_MIN_NODES = 25
        llm = FakeLLM(['{"documents": [1, 2]}'])
        main.get_llm = lambda m=None: llm
        _qa, meta, _ex = main._build_multi_doc_context([1, 2], "elma ve armut", "m")
        self.assertFalse(meta["descent_ran"])


if __name__ == "__main__":
    unittest.main()
