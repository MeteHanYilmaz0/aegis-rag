# Benchmark Geçerlilik Düzeltmeleri — Uygulama Planı

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Aegis'in QASPER/FinanceBench ölçümlerini geçerli kılan iki metodolojik hatayı düzeltmek: (1) QASPER'da ağaç mekanizmasının yapısal olarak kapalı kalması, (2) retrieval kalitesinin ölçülmemesi (yalnız cevap-F1 var).

**Architecture:** QASPER bölüm adlarındaki `" ::: "` hiyerarşisi Markdown seviyesine çevrilir; descent eşiği ortam değişkeniyle ezilebilir olur ve her yanıt `descent_ran` bayrağı taşır (benchmark "descent kapsama %" raporlar). Yanıta opsiyonel `context_blocks` eklenir; altın **evidence** paragraflarının bağlamda bulunma oranı (`evidence_recall`, deterministik karakter n-gram containment) yeni bir metrik olarak rapor/ablation/zincir tablolarına girer.

**Tech Stack:** Python 3.10+, FastAPI, unittest (pytest DEĞİL), `src.engine.rerank.char_ngrams/_containment` (mevcut), `requests`.

## Global Constraints

- Çalışma dizini proje kökü (`C:\Users\mete_\Desktop\aegis-rag`); modüller `src.paket.modul` olarak import edilir (`src/` PEP 420 namespace paketi, `__init__.py` yok).
- Testler **unittest** ile: `python -m unittest tests.test_x -v`; tam suite: `python -m unittest discover tests` (şu an **119 test geçiyor, 1 skip**; hiçbiri kırılmamalı).
- Kod yorumları/prompt'lar/dokümanlar **Türkçe**.
- Commit mesajı Türkçe, **`Co-Authored-By` trailer'ı EKLENMEZ**.
- Yeni bağımlılık **yok**. Yeni sabitler `src/config.py`'ye, `AEGIS_*` env override ile.
- **`project_brain.md`'ye dokunma** (arşiv). Canlı doküman: `CLAUDE.md`, `BENCHMARK_PLAN.md`.
- Kanıtlanmış tek-belge davranışı korunmalı: `source_label=""` ve `ablation=None` iken `_gather_doc_context` çıktısı/trace'i değişmemeli (yalnız yeni alan eklenir).
- Canlı Ollama **yok**; tüm testler sahte LLM/DB ile (bkz. `tests/test_multidoc.py` içindeki `FakeDB`, `FakeLLM`).
- Windows konsolu cp1254: konsola `print` edilen metinlerde `→` gibi cp1254-dışı karakter kullanma (`->` kullan). Dosyaya yazılan Markdown'da serbest.

---

## Dosya Haritası

| Dosya | Sorumluluk | Görev |
|---|---|---|
| `src/eval/datasets.py` | QASPER `:::` hiyerarşisi; golden girdilerine `evidence` | 1, 6 |
| `src/config.py` | `DESCENT_MIN_NODES` env; `EVIDENCE_MATCH_THRESHOLD` | 2, 5 |
| `src/backend/main.py` | `descent_ran` meta; `return_context` → `context_blocks` | 2, 4 |
| `src/eval/metrics.py` | `evidence_hit`, `evidence_recall` | 5 |
| `tests/benchmark_suite.py` | descent kapsama + recall kolonları | 3, 6 |
| `tests/test_eval.py`, `tests/test_ablation_chain.py`, `tests/test_multidoc.py` | testler | 1–6 |
| `BENCHMARK_PLAN.md`, `CLAUDE.md` | doküman | 6 |

---

### Task 1: QASPER `:::` hiyerarşisini Markdown seviyesine çevir

**Files:**
- Modify: `src/eval/datasets.py` (`qasper_paper_markdown`, ~satır 100-115)
- Test: `tests/test_eval.py` (`TestQasperLoader`)

**Interfaces:**
- Produces: `qasper_paper_markdown(paper: dict) -> str` — `section_name` içindeki `" ::: "` ayraçları iç içe başlığa çevrilir: ilk parça `##`, ikinci `###`, üçüncü `####`; başlık satırında yalnız **son parça** yazılır. Ardışık bölümlerde tekrar eden üst parçalar **bir kez** yazılır (aynı ebeveyn altındaki alt-bölümler aynı `##` altında toplanır).

**Neden:** QASPER'ın `full_text[].section_name` alanı `"Experiments ::: Setup ::: Datasets"` biçiminde hiyerarşi taşır. Şu anki renderer her bölümü `##` yapıyor → düz ağaç (8–12 düğüm) → `DESCENT_MIN_NODES=25` altında descent hiç koşmuyor → ağaç mekanizması ölçülemiyor.

- [ ] **Step 1: Başarısız testi yaz**

`tests/test_eval.py` içindeki `TestQasperLoader` sınıfına ekle:

```python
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
```

- [ ] **Step 2: Testin başarısız olduğunu doğrula**

Run: `python -m unittest tests.test_eval.TestQasperLoader -v`
Expected: `test_paper_markdown_nested_sections` FAIL (`### Setup` yerine `## Experiments ::: Setup` üretiliyor).

- [ ] **Step 3: `qasper_paper_markdown`'ı yeniden yaz**

`src/eval/datasets.py` içindeki mevcut fonksiyonu tamamen şununla değiştir:

```python
def qasper_paper_markdown(paper: dict) -> str:
    """
    Bir QASPER paper'ını indekslenebilir Markdown'a çevirir (başlık + abstract + bölümler).

    QASPER `section_name` alanı `"A ::: B ::: C"` biçiminde hiyerarşi taşır. Bu hiyerarşi
    Markdown seviyesine çevrilir (`## A`, `### B`, `#### C`); böylece Aegis GERÇEK belge
    yapısını görür (düz ağaç → descent hiç koşmaz sorunu). Tekrar eden üst parçalar yalnız
    bir kez yazılır; ebeveyni hiç görünmemiş alt-bölüm için ebeveyn başlığı üretilir.
    """
    lines = []
    if paper.get("title"):
        lines.append(f"# {paper['title'].strip()}")
    if paper.get("abstract"):
        lines += ["", "## Abstract", "", paper["abstract"].strip()]

    emitted = []   # şu ana kadar yazılmış başlık yolu (parça listesi)
    for sec in (paper.get("full_text") or []):
        raw = (sec.get("section_name") or "").strip()
        parts = [p.strip() for p in raw.split(":::") if p.strip()] if raw else []
        if parts:
            # Ortak önek uzunluğu: yazılmış yol ile yeni yolun ilk kaç parçası aynı?
            common = 0
            while common < min(len(parts), len(emitted)) and parts[common] == emitted[common]:
                common += 1
            # Ortak önekten sonrasını (ebeveynler dahil) yaz → yetim alt-bölüm ebeveyn kazanır.
            for depth in range(common, len(parts)):
                level = min(depth + 2, 6)          # ilk parça ## (H2), sonra ###, #### ... (H6 tavan)
                lines += ["", f"{'#' * level} {parts[depth]}"]
            emitted = parts
        for para in (sec.get("paragraphs") or []):
            if para and para.strip():
                lines += ["", para.strip()]
    return "\n".join(lines)
```

- [ ] **Step 4: Testlerin geçtiğini doğrula**

Run: `python -m unittest tests.test_eval -v`
Expected: tüm `TestQasperLoader` testleri PASS (mevcut `test_paper_markdown` de geçmeli — `## Introduction`, `## Abstract` korunuyor).

- [ ] **Step 5: Tam suite + commit**

Run: `python -m unittest discover tests`
Expected: `OK (skipped=1)`, 121 test.

```bash
git add src/eval/datasets.py tests/test_eval.py
git commit -m "fix(eval): QASPER ':::' hiyerarsisi Markdown seviyesine cevrildi (duz agac sorunu)"
```

---

### Task 2: Descent eşiği env ile ezilebilir + `descent_ran` bayrağı

**Files:**
- Modify: `src/config.py:89` (`DESCENT_MIN_NODES = 25`)
- Modify: `src/backend/main.py` — `_gather_doc_context` (return dict, ~satır 687), `_build_query_context` meta (~satır 720), `_flat_rag_context` meta (~satır 545), `_build_multi_doc_context` meta (~satır 800)
- Test: `tests/test_ablation_chain.py`

**Interfaces:**
- Produces: `config.DESCENT_MIN_NODES` artık `int(os.getenv("AEGIS_DESCENT_MIN_NODES", "25"))`.
- Produces: `_gather_doc_context(...)` dönüş sözlüğüne `"descent_ran": bool` eklenir (descent LLM'i gerçekten çağrıldı mı). Yanıt meta'sına `"descent_ran": bool` eklenir — tek-belge (`_build_query_context`), `flat_rag` (`False`), çok-belge (seçilen belgelerden **herhangi birinde** koştuysa `True`).

**Neden:** Benchmark'ta descent'in gerçekten koştuğu doğrulanmadan ablation tablosu okunamaz ("ağaç katkısı 0" = mekanizma kötü mü, hiç çalışmadı mı?). Env override ile benchmark tüm belgelerde descent'i açar (`AEGIS_DESCENT_MIN_NODES=0`); üretimde 25 kalır (hız).

- [ ] **Step 1: Başarısız testleri yaz**

`tests/test_ablation_chain.py` dosyasının sonuna (`if __name__` bloğundan önce) ekle:

```python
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
        config.DESCENT_MIN_NODES = 0
        main.get_llm = lambda m=None: FakeLLM([
            '{"documents": [1, 2]}',
            '{"select": [2], "descend": [], "confidence": "HIGH"}',
            '{"select": [2], "descend": [], "confidence": "HIGH"}',
        ])
        _qa, meta, _ex = main._build_multi_doc_context([1, 2], "elma ve armut", "m")
        self.assertTrue(meta["descent_ran"])
```

Dosyanın en üstündeki import'lara `from src import config` ekle (zaten `from src.backend import main` ve `from tests.test_multidoc import FakeDB, FakeLLM` var).

- [ ] **Step 2: Başarısız olduğunu doğrula**

Run: `python -m unittest tests.test_ablation_chain.TestDescentRanFlag -v`
Expected: 4 test FAIL/ERROR (`KeyError: 'descent_ran'`).

- [ ] **Step 3: `config.py`'yi güncelle**

`src/config.py` satır 89'daki

```python
DESCENT_MIN_NODES = 25
```

satırını şununla değiştir:

```python
# Benchmark'ta AEGIS_DESCENT_MIN_NODES=0 ile her belgede descent zorlanır; aksi halde küçük/düz
# ağaçlı belgelerde (örn. QASPER makaleleri) ağaç mekanizması hiç çalışmaz ve ablation zinciri
# "ağaç katkısı 0" diye YANLIŞ sonuç verir (mekanizma kötü değil, hiç koşmadı). Üretimde 25 (hız).
DESCENT_MIN_NODES = int(os.getenv("AEGIS_DESCENT_MIN_NODES", "25"))
```

- [ ] **Step 4: `_gather_doc_context` `descent_ran` üretsin**

`src/backend/main.py` içinde `_gather_doc_context`'in descent bloğunu güncelle. Mevcut:

```python
    if _should_run_descent(nodes):
        # Ablation kademesi: ısı ipucu hiç yok (tree_only) / ham ısı (dual) / atalara yayılmış (tam).
        if flags["heat_prop"]:
```

Bunun **hemen üstüne** şu satırı ekle:

```python
    descent_ran = _should_run_descent(nodes)   # benchmark kapsama kolonu için (Faz 6.6 düzeltme)
```

ve `if _should_run_descent(nodes):` satırını `if descent_ran:` yap. Sonra fonksiyonun sonundaki return'ü:

```python
    return {"has_nodes": True, "blocks": context_blocks, "tokens": tokens,
            "structural_roots": structural_roots, "heatmap_top": heatmap_top,
            "heatmap_scores": heatmap_scores, "descent_ok": descent_ok}
```

şununla değiştir:

```python
    return {"has_nodes": True, "blocks": context_blocks, "tokens": tokens,
            "structural_roots": structural_roots, "heatmap_top": heatmap_top,
            "heatmap_scores": heatmap_scores, "descent_ok": descent_ok,
            "descent_ran": descent_ran}
```

Fonksiyon başındaki `empty` sözlüğüne de `"descent_ran": False` ekle:

```python
    empty = {"has_nodes": False, "blocks": [], "tokens": 0, "structural_roots": set(),
             "heatmap_top": [], "heatmap_scores": {}, "descent_ok": False, "descent_ran": False}
```

- [ ] **Step 5: Üç meta sözlüğüne `descent_ran` ekle**

`_build_query_context` meta'sında `"fallback_triggered": not doc["descent_ok"],` satırının altına:

```python
        "descent_ran": doc["descent_ran"],
```

`_flat_rag_context` meta'sında `"fallback_triggered": True, "context_tokens": tokens,` satırının altına:

```python
        "descent_ran": False,
```

`_build_multi_doc_context`'te döngü öncesi `any_descent = False` satırının altına `any_ran = False` ekle; döngü içinde `any_descent = any_descent or doc["descent_ok"]` satırının altına:

```python
        any_ran = any_ran or doc["descent_ran"]
```

ve meta'da `"fallback_triggered": not any_descent,` satırının altına:

```python
        "descent_ran": any_ran,
```

- [ ] **Step 6: Testlerin geçtiğini doğrula**

Run: `python -m unittest tests.test_ablation_chain -v`
Expected: tümü PASS (eski 12 + yeni 4).

- [ ] **Step 7: Tam suite + commit**

Run: `python -m unittest discover tests`
Expected: `OK (skipped=1)`, 125 test.

```bash
git add src/config.py src/backend/main.py tests/test_ablation_chain.py
git commit -m "feat: descent esigi env ile ezilebilir + yanitta descent_ran bayragi (benchmark kapsama)"
```

---

### Task 3: Benchmark'a "descent kapsama %" kolonu

**Files:**
- Modify: `tests/benchmark_suite.py` — `run_case` (satır 63-66), `_summary` (satır 69-84), ana rapor (satır 171-179), ablation tablosu (satır 182-186), zincir tablosu (satır 137-144), `run_chain` print (satır 116-117)

**Interfaces:**
- Consumes: yanıt JSON'undaki `descent_ran: bool` (Task 2).
- Produces: `_summary(results)["descent_cov"]` → 0-100 arası yüzde (float). Raporlarda "Descent%" kolonu.

**Neden:** Okur, "Δ F1 = 0" satırının mekanizma başarısızlığı mı yoksa mekanizmanın hiç koşmaması mı olduğunu bu kolondan anlar. Bu kolon olmadan ablation tablosu bilimsel olarak okunamaz.

Not: `benchmark_suite.py` canlı backend gerektirir; birim testi yok. Doğrulama: `python -c "import tests.benchmark_suite"` import hatasız + `_summary`'nin sahte sonuçlarla çalıştığı küçük bir test (aşağıda).

- [ ] **Step 1: `_summary` için birim testi yaz**

Yeni dosya `tests/test_benchmark_summary.py`:

```python
"""benchmark_suite._summary saf bir toplayıcıdır; canlı backend olmadan test edilebilir."""
import unittest
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from tests import benchmark_suite as bs


class TestSummaryDescentCoverage(unittest.TestCase):
    def _r(self, ran, f1=0.5):
        return {"passed": True, "latency": 1.0, "routing_hit": None, "has_gold": True,
                "score": {"em": 0.0, "f1": f1, "contains": 1.0}, "descent_ran": ran}

    def test_coverage_percent(self):
        s = bs._summary([self._r(True), self._r(True), self._r(False), self._r(False)])
        self.assertEqual(s["descent_cov"], 50.0)

    def test_missing_flag_counts_as_not_ran(self):
        r = self._r(True); r.pop("descent_ran")
        s = bs._summary([r, self._r(True)])
        self.assertEqual(s["descent_cov"], 50.0)

    def test_empty(self):
        self.assertEqual(bs._summary([])["descent_cov"], 0.0)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Başarısız olduğunu doğrula**

Run: `python -m unittest tests.test_benchmark_summary -v`
Expected: 3 test ERROR (`KeyError: 'descent_cov'`).

- [ ] **Step 3: `run_case` `descent_ran` taşısın**

`tests/benchmark_suite.py` satır 63-66'daki return'ü şununla değiştir:

```python
    return {"passed": hit and not bad, "latency": latency, "routing_hit": routing,
            "score": score, "has_gold": bool(expect),
            "policy": data.get("execution_policy", "-"), "tokens": data.get("context_tokens"),
            "fallback": data.get("fallback_triggered"),
            "descent_ran": bool(data.get("descent_ran", False))}
```

- [ ] **Step 4: `_summary` kapsama hesaplasın**

`_summary` içinde `agg = metrics.aggregate(scores)` satırının altına:

```python
    ran = sum(1 for r in results if r.get("descent_ran"))
```

ve return sözlüğüne (`"scored": agg["n"],` satırından sonra):

```python
        "descent_cov": round(100 * ran / n, 1) if n else 0.0,
```

- [ ] **Step 5: Raporlara kolonu ekle**

Ana rapor: satır 172 `out.append(f"- **Routing isabeti:** {sf['routing']}")` satırını şununla değiştir:

```python
    out.append(f"- **Routing isabeti:** {sf['routing']}  |  **Descent kapsama:** %{sf['descent_cov']:.0f} "
               f"(descent'in gerçekten koştuğu sorgu oranı; <%100 ise AEGIS_DESCENT_MIN_NODES=0 ile koş)")
```

Ablation tablosu (satır 183-185): başlık ve iki satırı şununla değiştir:

```python
                "| Mod | Geçen | Pass% | EM% | F1% | Descent% | Ort. gecikme |", "|---|---|---|---|---|---|---|",
                f"| **Aegis (tam motor)** | {sf['passed']}/{sf['n']} | %{sf['pass_rate']:.0f} | %{sf['em']:.1f} | %{sf['f1']:.1f} | %{sf['descent_cov']:.0f} | {sf['avg_latency']:.1f}s |",
                f"| Saf RAG (ağaç/descent kapalı) | {sr['passed']}/{sr['n']} | %{sr['pass_rate']:.0f} | %{sr['em']:.1f} | %{sr['f1']:.1f} | %{sr['descent_cov']:.0f} | {sr['avg_latency']:.1f}s |",
```

Zincir tablosu (satır 137-138 başlık, 142-143 satır):

```python
               "| Kademe | Mekanizma | Pass% | EM% | F1% | Δ F1 | Descent% | Ort. gecikme | p95 |",
               "|---|---|---|---|---|---|---|---|---|"]
```

```python
            out.append(f"| `{mode}` | {label} | %{s['pass_rate']:.0f} | %{s['em']:.1f} | "
                       f"%{s['f1']:.1f} | {delta} | %{s['descent_cov']:.0f} | {s['avg_latency']:.1f}s | {s['p95']:.1f}s |")
```

Zincir notlarına (satır 145 `out += [...]` listesinin başına) ekle:

```python
                "> **Descent%** = descent'in gerçekten koştuğu sorgu oranı. `flat_rag`'da tanım gereği 0; "
                "diğer kademelerde %100 değilse ağaç mekanizması ölçülmemiştir → AEGIS_DESCENT_MIN_NODES=0 ile yeniden koş.",
```

`run_chain` print'ine (satır 116-117) `Descent%` ekle:

```python
        print(f"  [zincir] {mode:10s} pass %{s['pass_rate']:.0f} | EM %{s['em']:.1f} | "
              f"F1 %{s['f1']:.1f} | descent %{s['descent_cov']:.0f} | {s['avg_latency']:.1f}s")
```

- [ ] **Step 6: Doğrula + commit**

Run: `python -m unittest tests.test_benchmark_summary -v` → 3 PASS.
Run: `python -c "import tests.benchmark_suite; print('import ok')"` → `import ok`.
Run: `python -m unittest discover tests` → `OK (skipped=1)`, 128 test.

```bash
git add tests/benchmark_suite.py tests/test_benchmark_summary.py
git commit -m "feat(bench): descent kapsama % kolonu (ablation tablosu okunabilirligi)"
```

---

### Task 4: Yanıtta opsiyonel `context_blocks` (retrieval ölçümü için)

**Files:**
- Modify: `src/backend/main.py` — `QueryRequest` (~satır 44-51), `_build_query_context` meta, `_flat_rag_context` meta, `_build_multi_doc_context` meta, `_prepare_context` (~satır 810)
- Test: `tests/test_multidoc.py` (`TestPrepareContext`)

**Interfaces:**
- Produces: `QueryRequest.return_context: bool = False`. Üç builder meta'ya `"_context_blocks": List[str]` (dahili) koyar; `_prepare_context` bunu **her zaman** `pop` eder ve yalnız `payload.return_context` True ise `meta["context_blocks"]` olarak geri koyar. Böylece UI/normal istemciler payload büyümesi görmez.

- [ ] **Step 1: Başarısız testleri yaz**

`tests/test_multidoc.py` içindeki `TestPrepareContext` sınıfına ekle:

```python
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
```

- [ ] **Step 2: Başarısız olduğunu doğrula**

Run: `python -m unittest tests.test_multidoc.TestPrepareContext -v`
Expected: `test_context_blocks_returned_on_request` ve `test_context_blocks_multi_doc` FAIL (`return_context` bilinmeyen alan → pydantic yok sayar; `context_blocks` yok).

- [ ] **Step 3: `QueryRequest`'e alan ekle**

`class QueryRequest` içinde `history: ...` satırının altına:

```python
    return_context: bool = False      # True → meta'ya `context_blocks` eklenir (retrieval-recall ölçümü)
```

- [ ] **Step 4: Üç builder `_context_blocks` koysun**

`_build_query_context` meta'sına (`"trace": trace,` satırının üstüne):

```python
        "_context_blocks": list(doc["blocks"]),
```

`_flat_rag_context` meta'sına (`"heatmap_scores": heatmap_scores, "trace": trace,` satırının üstüne):

```python
        "_context_blocks": list(blocks),
```

`_build_multi_doc_context` meta'sına (`"trace": trace,` satırının üstüne):

```python
        "_context_blocks": list(all_blocks),
```

- [ ] **Step 5: `_prepare_context` alanı yönetsin**

`_prepare_context` içinde `if effective_query != payload.query:` bloğundan **önce** ekle:

```python
    # Dahili bağlam blokları: yalnız açıkça istenirse (benchmark retrieval-recall) yanıta girer.
    blocks = result[1].pop("_context_blocks", [])
    if payload.return_context:
        result[1]["context_blocks"] = blocks
```

- [ ] **Step 6: Doğrula + commit**

Run: `python -m unittest tests.test_multidoc -v` → tümü PASS.
Run: `python -m unittest discover tests` → `OK (skipped=1)`, 131 test.

```bash
git add src/backend/main.py tests/test_multidoc.py
git commit -m "feat: QueryRequest.return_context -> meta.context_blocks (opt-in, retrieval olcumu)"
```

---

### Task 5: `evidence_recall` metriği

**Files:**
- Modify: `src/eval/metrics.py` (dosya sonuna)
- Modify: `src/config.py` (`GROUNDING_MIN_OVERLAP` satırının altına)
- Test: `tests/test_eval.py` (yeni sınıf)

**Interfaces:**
- Produces: `config.EVIDENCE_MATCH_THRESHOLD = float(os.getenv("AEGIS_EVIDENCE_MATCH_THRESHOLD", "0.5"))`.
- Produces: `metrics.evidence_hit(evidence: str, context: str, threshold: float = None) -> bool` ve `metrics.evidence_recall(context: str, evidences: List[str], threshold: float = None) -> float` (0.0–1.0; `evidences` boşsa `0.0`).
- Yöntem: `src.engine.rerank.char_ngrams` + `_containment` — kanıt paragrafının karakter 3-gram'larının ne kadarı bağlamda geçiyor. 700 karakterlik chunk'lar uzun paragrafı parçalar; containment kısmi eşleşmeyi de yakalar (0.5 = paragrafın en az yarısı retrieve edilmiş).

**Neden:** Cevap-F1, retrieval'ı (tez) 8B modelin ifade becerisiyle karıştırır. QASPER/FinanceBench altın **evidence** veriyor; "doğru yer bulundu mu?" doğrudan ölçülmeli.

- [ ] **Step 1: Başarısız testleri yaz**

`tests/test_eval.py` içinde `TestMetrics` sınıfından sonra ekle:

```python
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
```

- [ ] **Step 2: Başarısız olduğunu doğrula**

Run: `python -m unittest tests.test_eval.TestEvidenceRecall -v`
Expected: 5 ERROR (`AttributeError: module 'src.eval.metrics' has no attribute 'evidence_hit'`).

- [ ] **Step 3: Config sabiti**

`src/config.py`'de `GROUNDING_MIN_OVERLAP = ...` satırının altına:

```python
# Retrieval-recall (Faz 6.2 düzeltme): altın kanıt paragrafının karakter n-gram'larının bu oranı
# bağlamda geçiyorsa "bulundu" sayılır. Cevap-F1'den bağımsız, tezi ("yapı doğru yeri bulur")
# doğrudan ölçen deterministik metrik. 0.5 = paragrafın en az yarısı retrieve edilmiş.
EVIDENCE_MATCH_THRESHOLD = float(os.getenv("AEGIS_EVIDENCE_MATCH_THRESHOLD", "0.5"))
```

- [ ] **Step 4: Metrikleri yaz**

`src/eval/metrics.py` — import bloğuna ekle:

```python
from src import config
from src.engine.rerank import char_ngrams, _containment
```

Dosya sonuna ekle:

```python
def evidence_hit(evidence: str, context: str, threshold: float = None) -> bool:
    """
    Altın kanıt paragrafı bağlamda bulundu mu? Karakter n-gram containment (kanıtın ne kadarı
    bağlamda geçiyor) eşiği aşarsa True. Chunk'lama paragrafı bölse bile kısmi eşleşmeyi yakalar.
    """
    threshold = config.EVIDENCE_MATCH_THRESHOLD if threshold is None else threshold
    if not (evidence or "").strip() or not (context or "").strip():
        return False
    return _containment(char_ngrams(evidence), char_ngrams(context)) >= threshold


def evidence_recall(context: str, evidences: List[str], threshold: float = None) -> float:
    """Altın kanıtların bağlamda bulunma oranı [0,1]. Kanıt yoksa 0.0 (ölçülemedi)."""
    evidences = [e for e in (evidences or []) if (e or "").strip()]
    if not evidences:
        return 0.0
    hits = sum(1 for e in evidences if evidence_hit(e, context, threshold))
    return round(hits / len(evidences), 4)
```

- [ ] **Step 5: Doğrula + commit**

Run: `python -m unittest tests.test_eval -v` → tümü PASS.
Run: `python -m unittest discover tests` → `OK (skipped=1)`, 136 test.

```bash
git add src/eval/metrics.py src/config.py tests/test_eval.py
git commit -m "feat(eval): evidence_recall - retrieval kalitesini cevap-F1'den bagimsiz olc"
```

---

### Task 6: Golden set `evidence` taşısın + benchmark Recall kolonu + doküman

**Files:**
- Modify: `src/eval/datasets.py` (`to_golden_set`)
- Modify: `tests/benchmark_suite.py` (`run_case`, `_summary`, üç rapor tablosu, `run_chain` print)
- Modify: `BENCHMARK_PLAN.md` (Aşama 2/3/4 komutları + tablolar), `CLAUDE.md` (Değerlendirme kiti paragrafı)
- Test: `tests/test_eval.py` (`TestToGoldenSet`), `tests/test_benchmark_summary.py`

**Interfaces:**
- Consumes: `metrics.evidence_recall` (Task 5), `descent_ran`/`context_blocks` yanıt alanları (Task 2, 4).
- Produces: golden girdisinde `"evidence": List[str]` (boş olabilir). `run_case` → `"recall": float | None` (kanıt yoksa `None`), `"has_evidence": bool`. `_summary` → `"recall": float` (yüzde, yalnız kanıtlı sorular üzerinden ortalama), `"recall_n": int`.

- [ ] **Step 1: Başarısız testleri yaz**

`tests/test_eval.py` içindeki `TestToGoldenSet` sınıfına ekle:

```python
    def test_evidence_carried(self):
        recs = [datasets.Record("qasper", "p", "Q?", gold_answers=["a"], evidence=["ev1", "ev2"])]
        gs = datasets.to_golden_set(recs, {"p": 1})
        self.assertEqual(gs[0]["evidence"], ["ev1", "ev2"])

    def test_evidence_empty_list_when_absent(self):
        recs = [datasets.Record("qasper", "p", "Q?", gold_answers=["a"])]
        self.assertEqual(datasets.to_golden_set(recs, {"p": 1})[0]["evidence"], [])
```

`tests/test_benchmark_summary.py` içine yeni sınıf:

```python
class TestSummaryRecall(unittest.TestCase):
    def _r(self, recall):
        return {"passed": True, "latency": 1.0, "routing_hit": None, "has_gold": True,
                "score": {"em": 0.0, "f1": 0.5, "contains": 1.0}, "descent_ran": True,
                "recall": recall, "has_evidence": recall is not None}

    def test_recall_averages_only_evidence_cases(self):
        s = bs._summary([self._r(1.0), self._r(0.0), self._r(None)])
        self.assertEqual(s["recall"], 50.0)
        self.assertEqual(s["recall_n"], 2)

    def test_no_evidence_cases(self):
        s = bs._summary([self._r(None)])
        self.assertEqual(s["recall"], 0.0)
        self.assertEqual(s["recall_n"], 0)
```

- [ ] **Step 2: Başarısız olduğunu doğrula**

Run: `python -m unittest tests.test_eval.TestToGoldenSet tests.test_benchmark_summary -v`
Expected: `test_evidence_carried`, `test_evidence_empty_list_when_absent` FAIL (`KeyError: 'evidence'`); `TestSummaryRecall` 2 ERROR (`KeyError: 'recall'`).

- [ ] **Step 3: `to_golden_set` evidence taşısın**

`src/eval/datasets.py` `to_golden_set` içinde `entry = {...}` sözlüğüne `"expect_any": list(r.gold_answers),` satırından sonra:

```python
            "evidence": list(r.evidence),      # retrieval-recall için altın kanıt paragrafları
```

- [ ] **Step 4: `run_case` bağlam istesin + recall hesaplasın**

`tests/benchmark_suite.py` `run_case` başındaki payload'a `"return_context": True` ekle:

```python
    payload = {"document_id": case["document_id"], "query": case["query"],
               "model_name": case.get("model_name", "qwen3:8b"), "return_context": True}
```

`routing = None` satırından **önce** ekle:

```python
    # Retrieval-recall (cevap-F1'den bağımsız): altın kanıt bağlamda bulundu mu?
    evidence = [e for e in case.get("evidence", []) if e]
    recall = None
    if evidence:
        context_text = "\n\n".join(data.get("context_blocks", []))
        recall = metrics.evidence_recall(context_text, evidence)
```

Return sözlüğüne (`"descent_ran": ...` satırından sonra):

```python
            "recall": recall, "has_evidence": recall is not None}
```

(önceki satırın sonundaki `}` kaldırılıp virgülle bağlanır.)

- [ ] **Step 5: `_summary` recall toplasın**

`_summary` içinde `ran = ...` satırının altına:

```python
    recalls = [r["recall"] for r in results if r.get("has_evidence") and r.get("recall") is not None]
```

return sözlüğüne (`"descent_cov": ...` satırından sonra):

```python
        "recall": round(100 * sum(recalls) / len(recalls), 1) if recalls else 0.0,
        "recall_n": len(recalls),
```

- [ ] **Step 6: Raporlara Recall kolonu**

Ana rapor metrik tablosuna (`f"| Substring (contains) | %{sf['contains']:.1f} |",` satırından sonra):

```python
            f"| **Evidence Recall** (retrieval; {sf['recall_n']} kanıtlı soru) | %{sf['recall']:.1f} |",
```

Ablation tablosu başlık + iki satır (Task 3'teki halinin üstüne):

```python
                "| Mod | Geçen | Pass% | EM% | F1% | Recall% | Descent% | Ort. gecikme |", "|---|---|---|---|---|---|---|---|",
                f"| **Aegis (tam motor)** | {sf['passed']}/{sf['n']} | %{sf['pass_rate']:.0f} | %{sf['em']:.1f} | %{sf['f1']:.1f} | %{sf['recall']:.1f} | %{sf['descent_cov']:.0f} | {sf['avg_latency']:.1f}s |",
                f"| Saf RAG (ağaç/descent kapalı) | {sr['passed']}/{sr['n']} | %{sr['pass_rate']:.0f} | %{sr['em']:.1f} | %{sr['f1']:.1f} | %{sr['recall']:.1f} | %{sr['descent_cov']:.0f} | {sr['avg_latency']:.1f}s |",
                "", f"> **Fark:** Aegis, saf RAG'a göre **+{sf['pass_rate'] - sr['pass_rate']:.0f} puan** pass, **+{sf['f1'] - sr['f1']:.1f} puan** F1, **+{sf['recall'] - sr['recall']:.1f} puan** evidence recall."]
```

Zincir tablosu başlık/satır (Task 3'teki halinin üstüne) ve `Δ Recall` sütunu:

```python
               "| Kademe | Mekanizma | Pass% | EM% | F1% | Δ F1 | Recall% | Δ Recall | Descent% | Ort. gecikme | p95 |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        prev_f1, prev_rc = None, None
        for mode, label, s in rows:
            delta = "—" if prev_f1 is None else f"{s['f1'] - prev_f1:+.1f}"
            d_rc = "—" if prev_rc is None else f"{s['recall'] - prev_rc:+.1f}"
            out.append(f"| `{mode}` | {label} | %{s['pass_rate']:.0f} | %{s['em']:.1f} | "
                       f"%{s['f1']:.1f} | {delta} | %{s['recall']:.1f} | {d_rc} | %{s['descent_cov']:.0f} | "
                       f"{s['avg_latency']:.1f}s | {s['p95']:.1f}s |")
            prev_f1, prev_rc = s["f1"], s["recall"]
```

Zincir notlarına ekle:

```python
                "> **Recall%** = altın kanıt paragrafının bağlamda bulunma oranı (retrieval kalitesi; "
                "cevap-F1'den bağımsız, tezi doğrudan ölçer). **Δ Recall** = önceki kademeye göre.",
```

`run_chain` print'ine `recall %{s['recall']:.1f}` ekle:

```python
        print(f"  [zincir] {mode:10s} pass %{s['pass_rate']:.0f} | EM %{s['em']:.1f} | "
              f"F1 %{s['f1']:.1f} | recall %{s['recall']:.1f} | descent %{s['descent_cov']:.0f} | {s['avg_latency']:.1f}s")
```

- [ ] **Step 7: Dokümanlar**

`BENCHMARK_PLAN.md`:
- "0. Her koşuda kaydedilecek üst-veri" tablosuna satır: `| Descent eşiği | AEGIS_DESCENT_MIN_NODES (benchmark'ta 0 olmalı) |`
- Uyarı bloğuna: `> ⚠️ **Benchmark'ta \`$env:AEGIS_DESCENT_MIN_NODES="0"\` ayarla.** Aksi halde küçük ağaçlı belgelerde (QASPER) descent hiç koşmaz ve "ağaç katkısı 0" YANLIŞ sonucu çıkar. Rapordaki **Descent%** kolonu %100 değilse koşu geçersizdir.`
- Aşama 2, 3, 4, 5 komut bloklarında `aegis serve` satırının **önüne** `$env:AEGIS_DESCENT_MIN_NODES="0"` ekle.
- Aşama 3 tablosuna `Recall%` ve `Descent%` kolonları; Aşama 4 tablosuna `Recall% | Δ Recall | Descent%` kolonları ekle.
- Aşama 3 karar kapısına ekle: `**Recall** F1'den daha önemlidir: recall yüksek + F1 düşükse sorun sentezde (model), recall düşükse sorun retrieval'da (tez).`

`CLAUDE.md` "Değerlendirme kiti (Faz 6.2, `src/eval/`)" paragrafının sonuna ekle:

```
**Geçerlilik düzeltmeleri (2026-09-08):** (1) QASPER `:::` bölüm hiyerarşisi Markdown seviyesine çevrilir (düz ağaç → descent hiç koşmuyordu). (2) `DESCENT_MIN_NODES` env ile ezilebilir; **benchmark'ta `AEGIS_DESCENT_MIN_NODES=0`** — yanıttaki `descent_ran` + rapordaki **Descent%** kolonu descent'in gerçekten koştuğunu kanıtlar (yoksa ablation "ağaç katkısı 0" yanlış sonucu verir). (3) `QueryRequest.return_context=True` → `meta.context_blocks`; `metrics.evidence_recall` altın kanıt paragrafının bağlamda bulunma oranını ölçer (**Recall%** kolonu) — cevap-F1'den bağımsız, tezi doğrudan test eder.
```

- [ ] **Step 8: Doğrula + commit**

Run: `python -m unittest discover tests` → `OK (skipped=1)`, 140 test.
Run: `python -c "import tests.benchmark_suite; print('import ok')"` → `import ok`.
Run: `grep -n "Recall%" BENCHMARK_PLAN.md CLAUDE.md` → her ikisinde eşleşme var.

```bash
git add src/eval/datasets.py tests/benchmark_suite.py tests/test_eval.py tests/test_benchmark_summary.py BENCHMARK_PLAN.md CLAUDE.md
git commit -m "feat(bench): evidence recall kolonu + golden set evidence + benchmark dokumani (descent esigi 0)"
```

---

## Kabul Kriterleri (plan sonu)

1. `python -m unittest discover tests` → **140 test, OK (skipped=1)**.
2. `datasets.qasper_paper_markdown` `"A ::: B ::: C"` → `## A` / `### B` / `#### C`.
3. `/api/query` yanıtı `descent_ran` içerir; `return_context=True` ile `context_blocks` içerir, aksi halde içermez.
4. `benchmark_suite._summary` `descent_cov`, `recall`, `recall_n` üretir; üç rapor tablosunda `Recall%` ve `Descent%` kolonları var.
5. `BENCHMARK_PLAN.md` her benchmark komutunda `AEGIS_DESCENT_MIN_NODES=0` ayarlar.
6. Tek-belge varsayılan davranış (`ablation=None`, `source_label=""`, `DESCENT_MIN_NODES=25`) değişmedi — `tests/test_multidoc.py::TestSingleDocContext` ve `tests/test_ablation_chain.py` eski testleri geçmeye devam ediyor.
