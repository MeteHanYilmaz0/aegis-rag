import unittest
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi import HTTPException

from src.backend import main


# --------------------------------------------------------------------------- #
#  Sahte bileşenler (Ollama/DB gerektirmeden orkestrasyonu test etmek için)
# --------------------------------------------------------------------------- #
class FakeLLM:
    """Sıraya konmuş yanıtları döndürür; opsiyonel olarak hata fırlatır."""
    def __init__(self, replies=None, raises=False):
        self.replies = list(replies or [])
        self.raises = raises
        self.prompts = []

    def generate(self, prompt, temperature=None, json_mode=False):
        self.prompts.append(prompt)
        if self.raises:
            raise RuntimeError("LLM çöktü")
        return self.replies.pop(0) if self.replies else ""

    def generate_stream(self, prompt):
        yield self.generate(prompt)


class FakeDB:
    """
    İki belgeli minik depo. node_id'ler belge-içi (çakışma testi: her belgede 1..N).
    query_chroma, belge kimliğine göre o belgenin chunk'larını döndürür.
    """
    def __init__(self):
        # Belge 1: "elma" konulu, Belge 2: "armut" konulu.
        self.nodes = {
            1: [
                {"id": 1, "heading": "Elma Bölümü", "level": 1, "parent_id": None,
                 "path": "Elma Bölümü", "is_leaf": 0, "summary": "elma hakkinda"},
                {"id": 2, "heading": "Elma Detay", "level": 2, "parent_id": 1,
                 "path": "Elma Bölümü > Elma Detay", "is_leaf": 1,
                 "summary": "elma detayi", "content": "elma tatli bir meyvedir"},
            ],
            2: [
                {"id": 1, "heading": "Armut Bölümü", "level": 1, "parent_id": None,
                 "path": "Armut Bölümü", "is_leaf": 0, "summary": "armut hakkinda"},
                {"id": 2, "heading": "Armut Detay", "level": 2, "parent_id": 1,
                 "path": "Armut Bölümü > Armut Detay", "is_leaf": 1,
                 "summary": "armut detayi", "content": "armut sulu bir meyvedir"},
            ],
        }
        self.chunks = {
            1: [{"content": "elma tatli bir meyvedir", "metadata": {"document_id": 1, "node_id": 2,
                 "path": "Elma Bölümü > Elma Detay", "heading": "Elma Detay", "start_page": 3}, "similarity": 0.9}],
            2: [{"content": "armut sulu bir meyvedir", "metadata": {"document_id": 2, "node_id": 2,
                 "path": "Armut Bölümü > Armut Detay", "heading": "Armut Detay", "start_page": 5}, "similarity": 0.9}],
        }

        class _Emb:
            def embed_query(self, q):
                return [0.1, 0.2, 0.3]
        self.embedder = _Emb()

    def get_documents(self):
        return [{"id": 1, "filename": "elma.pdf"}, {"id": 2, "filename": "armut.pdf"}]

    def get_document_nodes(self, document_id):
        return list(self.nodes.get(document_id, []))

    def get_children(self, document_id, parent_node_id):
        return [n for n in self.nodes.get(document_id, []) if n["parent_id"] == parent_node_id]

    def query_chroma(self, document_id, query, top_k=10, node_ids=None, query_embedding=None):
        hits = [dict(h) for h in self.chunks.get(document_id, [])]
        if node_ids is not None:
            hits = [h for h in hits if h["metadata"]["node_id"] in node_ids]
        return hits[:top_k]


class _PatchMixin:
    def setUp(self):
        self._orig_db = main.db_manager
        self._orig_get_llm = main.get_llm
        self.db = FakeDB()
        main.db_manager = self.db

    def tearDown(self):
        main.db_manager = self._orig_db
        main.get_llm = self._orig_get_llm

    def set_llm(self, llm):
        main.get_llm = lambda m=None: llm


# --------------------------------------------------------------------------- #
#  1. Soru yoğunlaştırma (history)
# --------------------------------------------------------------------------- #
class TestCondense(_PatchMixin, unittest.TestCase):
    def test_no_history_returns_raw(self):
        self.set_llm(FakeLLM(["YOK"]))
        self.assertEqual(main._condense_question("m", "peki o ne", None), "peki o ne")

    def test_history_rewrites(self):
        self.set_llm(FakeLLM(["Guardrail ne ise yarar?"]))
        out = main._condense_question("m", "peki o ne ise yarar",
                                      [{"role": "user", "content": "Guardrail nedir"}])
        self.assertEqual(out, "Guardrail ne ise yarar?")

    def test_llm_failure_falls_back_to_raw(self):
        self.set_llm(FakeLLM(raises=True))
        out = main._condense_question("m", "ham soru", [{"role": "user", "content": "x"}])
        self.assertEqual(out, "ham soru")

    def test_empty_output_falls_back(self):
        self.set_llm(FakeLLM([""]))
        out = main._condense_question("m", "ham", [{"role": "user", "content": "x"}])
        self.assertEqual(out, "ham")


# --------------------------------------------------------------------------- #
#  2. document_id çözümleme
# --------------------------------------------------------------------------- #
class TestResolveDocIds(unittest.TestCase):
    def _req(self, **kw):
        return main.QueryRequest(query="q", **kw)

    def test_document_ids_priority_and_dedupe(self):
        self.assertEqual(main._resolve_document_ids(self._req(document_ids=[2, 2, 3])), [2, 3])

    def test_document_id_fallback(self):
        self.assertEqual(main._resolve_document_ids(self._req(document_id=7)), [7])

    def test_none_raises(self):
        with self.assertRaises(HTTPException):
            main._resolve_document_ids(self._req())


# --------------------------------------------------------------------------- #
#  3. Belge seçimi (çapraz-belge sıfırıncı seviye)
# --------------------------------------------------------------------------- #
class TestSelectDocuments(_PatchMixin, unittest.TestCase):
    def _docs(self):
        return [{"id": 1, "filename": "elma.pdf", "summary": "elma"},
                {"id": 2, "filename": "armut.pdf", "summary": "armut"}]

    def test_single_doc_no_llm(self):
        self.set_llm(FakeLLM(raises=True))   # çağrılmamalı
        self.assertEqual(main._select_documents("m", "q", [self._docs()[0]]), [1])

    def test_llm_selects_subset(self):
        self.set_llm(FakeLLM(['{"documents": [2]}']))
        self.assertEqual(main._select_documents("m", "armut?", self._docs()), [2])

    def test_bad_json_falls_back_to_all(self):
        self.set_llm(FakeLLM(["bozuk"]))
        self.assertEqual(sorted(main._select_documents("m", "q", self._docs())), [1, 2])


# --------------------------------------------------------------------------- #
#  4. Uçtan uca çekirdek (tek + çok belge) — refactor'ı kilitler
# --------------------------------------------------------------------------- #
class TestSingleDocContext(_PatchMixin, unittest.TestCase):
    def test_single_doc_pipeline(self):
        # Descent atlanır (küçük ağaç) → ısı-kapsamlı arama; elma pasajı gelmeli.
        self.set_llm(FakeLLM([]))
        qa_prompt, meta, extractive = main._build_query_context(1, "elma nedir", "m")
        self.assertIn("elma tatli", qa_prompt)
        self.assertIn(meta["execution_policy"], ("Recursive Descent", "Isı-Kapsamlı Fallback"))
        self.assertIn("trace", meta)

    def test_missing_doc_raises(self):
        self.set_llm(FakeLLM([]))
        with self.assertRaises(HTTPException):
            main._build_query_context(999, "q", "m")


class TestMultiDocContext(_PatchMixin, unittest.TestCase):
    def test_both_documents_contribute(self):
        # Belge seçimi ikisini de seçer → hem elma hem armut pasajı bağlamda olmalı.
        self.set_llm(FakeLLM(['{"documents": [1, 2]}']))
        qa_prompt, meta, extractive = main._build_multi_doc_context([1, 2], "elma ve armut", "m")
        self.assertIn("elma tatli", qa_prompt)
        self.assertIn("armut sulu", qa_prompt)
        self.assertIn("belge", meta["execution_policy"].lower())

    def test_selection_narrows_to_one(self):
        self.set_llm(FakeLLM(['{"documents": [2]}']))
        qa_prompt, meta, _ = main._build_multi_doc_context([1, 2], "armut?", "m")
        self.assertIn("armut sulu", qa_prompt)
        self.assertNotIn("elma tatli", qa_prompt)


class TestPrepareContext(_PatchMixin, unittest.TestCase):
    def _req(self, **kw):
        return main.QueryRequest(query=kw.pop("query", "elma nedir"), **kw)

    def test_single_doc_routing_no_history(self):
        self.set_llm(FakeLLM([]))   # küçük ağaç → descent atlanır, LLM çağrısı yok
        _qa, meta, _ex = main._prepare_context(self._req(document_id=1))
        self.assertNotIn("belge", meta["execution_policy"].lower())

    def test_multi_doc_routing(self):
        self.set_llm(FakeLLM(['{"documents": [1, 2]}']))
        _qa, meta, _ex = main._prepare_context(self._req(document_ids=[1, 2], query="elma ve armut"))
        self.assertIn("belge", meta["execution_policy"].lower())

    def test_condense_trace_inserted(self):
        # history verilirse yoğunlaştırma çağrısı yapılır; farklıysa trace başına not düşülür.
        self.set_llm(FakeLLM(["Elma tatli mi?"]))   # condense çıktısı ham sorudan farklı
        _qa, meta, _ex = main._prepare_context(
            self._req(document_id=1, query="peki tatli mi",
                      history=[{"role": "user", "content": "elma nedir"}]))
        self.assertTrue(meta["trace"][0].startswith("📝"))

    def test_context_blocks_hidden_by_default(self):
        self.set_llm(FakeLLM([]))
        _qa, meta, _ex = main._prepare_context(self._req(document_id=1))
        self.assertNotIn("context_blocks", meta)
        self.assertNotIn("_context_blocks", meta)     # dahili alan sızmaz

    def test_context_blocks_returned_on_request(self):
        self.set_llm(FakeLLM([]))
        _qa, meta, _ex = main._prepare_context(self._req(document_id=1, return_context=True))
        self.assertIn("context_blocks", meta)
        self.assertTrue(any("elma tatli" in b for b in meta["context_blocks"]))

    def test_context_blocks_multi_doc(self):
        self.set_llm(FakeLLM(['{"documents": [1, 2]}']))
        _qa, meta, _ex = main._prepare_context(
            self._req(document_ids=[1, 2], query="elma ve armut", return_context=True))
        joined = "\n".join(meta["context_blocks"])
        self.assertIn("elma tatli", joined)
        self.assertIn("armut sulu", joined)


if __name__ == "__main__":
    unittest.main()
