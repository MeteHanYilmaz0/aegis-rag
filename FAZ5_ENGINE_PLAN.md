# FAZ 5 — Aegis Engine: Parser- ve Model-Agnostik Belge Sohbet Motoru

> **İLERLEME (2026-07-05):** ✅ 5.1 (sözleşmeler) · ✅ 5.3 (retrieval tabanı) · ✅ 5.2 (dayanıklılık)
> · ✅ 5.4 (ablation) · ✅ 5.5 (çok-belge + sohbet) · ✅ 5.6 (servisleşme/sertleştirme) tamam ve
> commit'li. **Faz 5 BİTTİ.** Faz 6 başladı: ✅ 6.1 (dil-adaptif prompt'lar) · ✅ 6.3 (grounded-
> citation) tamam (87 test). **KALAN Faz 6: 6.2/6.4/6.5/6.6/6.7 — canlı ortam + dış veri seti +
> çoklu model gerektirir (bkz. §9 ilerleme notu).** Detaylar hafızada (`project-roadmap`).
>
> **5.5 notu:** Soru yoğunlaştırma (`history` → bağımsız soru, ucuz LLM, ham-soru yedeği),
> çapraz-belge routing (`document_ids` → belge-seçim sıfırıncı seviyesi → seçilen her belge için
> bölünmüş bütçeyle `_gather_doc_context`), UI çoklu-seçim + geçmiş gönderimi. Tek-belge yolu,
> paylaşılan `_gather_doc_context` çekirdeğine indirildi (drift yok, davranış korundu). Uyarı:
> çok-belge modunda UI ısı/seçim vurgusu bilinçli boş (node_id'ler belgeler arası çakışır).
>
> **5.6 notu:** Güvenlik (dosya-adı sanitize/path-traversal, `MAX_UPLOAD_MB`, CORS config'ten
> yerel UI'ye daraltıldı), `UPLOAD_STATUS` TTL temizliği, upload async okuma (`await file.read()`,
> event loop bloklanmaz), **sağlayıcı-duyarlı kapı+health** (openai_compat'ta Ollama gerekmez —
> incelemede işaretlenen motor-ihlali giderildi), `pyproject.toml` + `aegis serve|index|bench`
> konsol komutları (`pip install -e .` doğrulandı), `docs/INTEGRATION.md`. Async tam-httpx REDDEDİLDİ
> (kararlı gerekçe): sync `def` endpoint'ler zaten FastAPI thread havuzunda paralel; LLM yığınını
> async'e çevirmek her yere yayılan, canlı-model olmadan doğrulanamayan riskli bir yeniden-yazımdı.

> **Bu belge, uygulayıcı agent (Opus) için kendi kendine yeterli bir iş planıdır.**
> Mevcut mimariyi anlamak için **`CLAUDE.md`** okunmalıdır (canlı referans). `project_brain.md`
> yalnız Faz 1–4 tarihsel gerekçeleri için (arşiv; güncellenmiyor).
> Çalışma dizini proje köküdür; testler `python -m unittest discover tests` ile koşar (26 test, hepsi geçiyor olmalı).

---

## 0. Vizyon (ürünün tanımı)

Şirketler klasik RAG'dan verim alamıyor çünkü RAG **bilgi hiyerarşisini bilmiyor**. Aegis'in çözümü kanıtlandı: belgeden hiyerarşik ağaç çıkar (PageIndex mantığı), başlık içeriklerini vektör uzayında sakla, sorguda ağaçla NEREDE'yi, vektörle TAM CÜMLE'yi bul (çift-hat).

**Faz 5'in hedefi:** Bu kanıtlanmış çekirdeği bir **motora** dönüştürmek:

1. **Parser-agnostik** — şirket kendi parser'ını yazar (`BaseParser` sözleşmesi), motor gerisini halleder.
2. **Model-agnostik** — şirket istediği local LLM/embedder'ı takar (Ollama veya OpenAI-uyumlu local endpoint: vLLM, LM Studio, llama.cpp server). Zayıf modelle bile sistem çalışır (deterministik yedek merdiveni), güçlü modelle uçar.
3. **Ölçülebilir** — şirket kendi belgeleri + kendi bileşenleriyle "Aegis vs saf RAG" farkını tek komutla ölçebilir (ablation raporu). Satış argümanı budur.

**Değişmezler (dokunma):** ağaç veri modeli (`toc_nodes` + `node_id` köprüsü), recursive descent + çift-hat kapsam kesişimi + token bütçesi orkestrasyonu, cümle-duyarlı chunking, alıntılı sentez. Bunlar motorun kendisi. "Graph/DAG" fikri bilinçli olarak kapsam dışıdır (tree mantığı korunur).

---

## 1. Hedef mimari (katmanlar)

```
┌─────────────────────────────────────────────────────────┐
│  API / UI (FastAPI + Streamlit — referans istemci)       │
├─────────────────────────────────────────────────────────┤
│  AEGIS CORE ENGINE (değişmez çekirdek)                    │
│  • IR normalize → finalize_tree (depth fold, is_leaf)     │
│  • Index orchestration (özet + chunk + embed + store)     │
│  • Query orchestration (heatmap → descent → çift-hat      │
│    kapsam → scoped retrieval → bütçe → alıntılı sentez)   │
│  • Degradation ladder (her LLM adımının deterministik     │
│    yedeği)                                                │
├──────────────┬──────────────────┬───────────────────────┤
│ ParserRegistry│  LLMProvider     │  EmbedderProvider      │
│ (BaseParser)  │  (BaseLLM)       │  (BaseEmbedder)        │
├──────────────┼──────────────────┼───────────────────────┤
│ pymupdf       │ ollama           │ ollama (bge-m3, nomic) │
│ docling       │ openai-uyumlu    │ openai-uyumlu          │
│ chandra(ops.) │ (vLLM/LM Studio) │                        │
│ ŞİRKETİN KENDİ│ ŞİRKETİN KENDİ   │ ŞİRKETİN KENDİ         │
└──────────────┴──────────────────┴───────────────────────┘
         Depo: SQLite (ağaç) + ChromaDB (vektör) — mevcut
```

Anahtar ilke: **Core Engine hiçbir somut parser/model adı bilmez.** Yalnız sözleşmeleri bilir.

---

## 2. Sözleşmeler (yeni dosyalar)

### 2.1 `src/contracts/parser.py`
```python
@dataclass
class RawNode:
    """Her parser'ın üretmek ZORUNDA olduğu ara temsil (IR). Motorun tek girdisi."""
    heading: str
    level: int                      # 1 = en üst
    content: str                    # bu başlığın altındaki ham metin
    start_page: Optional[int] = None
    end_page: Optional[int] = None

class BaseParser(ABC):
    name: str                       # registry anahtarı ("pymupdf", "docling", "acme_custom")
    @abstractmethod
    def parse(self, file_path: str, progress_cb=None) -> list[RawNode]: ...
    def supports(self, file_path: str) -> bool:   # uzantı/format kontrolü
        return file_path.lower().endswith(".pdf")
```
- `src/parser/toc_extractor.py`'deki mevcut üç yol (bookmark / docling / pymupdf-sezgisel) bu arayüzün **üç somut adaptörü** olarak yeniden paketlenir (mantık AYNEN taşınır, yeniden yazılmaz).
- `ParserRegistry`: isim → sınıf; `config.PARSER="auto"` sıralı dener (bookmark → docling → pymupdf), `"acme_custom"` gibi harici sınıf yolu da (`"paket.modul:Sinif"`) import edebilmeli. **Şirket parser'ı tek dosya yazıp config'e adını koyar — motor kodu değişmez.**
- Motor tarafı: `RawNode` listesi → mevcut `finalize_tree` (id/parent/path üretimi + depth fold + is_leaf + gürültü filtresi). `finalize_tree` girişini RawNode'a uyarlamak gerekir (id/parent'ı level dizisinden stack ile motor kurar — `extract_toc_tree`'deki mevcut stack mantığı ortak yardımcıya çekilir).

### 2.2 `src/contracts/llm.py`
```python
class BaseLLM(ABC):
    @abstractmethod
    def generate(self, prompt: str, *, temperature=None, json_mode=False) -> str: ...
    @abstractmethod
    def generate_stream(self, prompt: str) -> Iterator[str]: ...
```
- `OllamaLLM` (mevcut `ollama_generate` + stream kodu buraya taşınır; `think` parametresi Ollama-özel detay olarak adaptör içinde kalır).
- `OpenAICompatLLM`: `base_url + model` ile herhangi bir OpenAI-uyumlu local sunucu (vLLM, LM Studio, llama.cpp). Sadece `requests` ile `/v1/chat/completions` — ekstra SDK bağımlılığı YOK.
- Config: `LLM_PROVIDER=ollama|openai_compat`, `LLM_BASE_URL`, `LLM_MODEL`.

### 2.3 `src/contracts/embedder.py`
- Mevcut `OllamaEmbedder` → `BaseEmbedder(embed_documents, embed_query)` arayüzüne uyarlanır + `OpenAICompatEmbedder` (`/v1/embeddings`).
- Koleksiyon metadata'sındaki `embed_model` mantığı korunur (model değişince otomatik yeniden kurulum) — provider+model birleşik anahtar olur.

**Kabul kriteri (Faz 5.1):** Mevcut 26 test geçer + yeni sözleşme testleri; `config` üzerinden pymupdf/docling seçimi ve sahte (fake) bir custom parser'ın uçtan uca indekslenebildiğini gösteren test; davranış birebir korunur (tez: docling ile 52 düğüm).

---

## 3. Zayıf-model dayanıklılığı — "sistem gücü" iddiasının teknik karşılığı (Faz 5.2)

Şirket 3B'lik model takarsa bile sistem çalışmalı. Her LLM adımı için **merdiven**:

| Adım | 1. deneme | 2. deneme | Deterministik yedek |
|---|---|---|---|
| Descent | JSON iste | parse hatasında 1 kez "SADECE JSON döndür, açıklama yazma" onarım çağrısı | ısı-kapsamlı arama (mevcut) |
| Özet | LLM özeti | — | çıkarımsal ilk-N cümle (mevcut) |
| Sentez | alıntılı sentez | — | en iyi 3 pasajı "Belgede bulunanlar:" başlığıyla ham sun (yeni: `EXTRACTIVE_ANSWER` modu — model tamamen çökerse bile kullanıcı pasajları alır) |

Ek işler:
- **Adaptif descent prompt'u**: frontier > 15 düğümse özetleri 200→100 karaktere kısalt; `confidence` alanını zayıf modeller dolduramıyorsa yokluğunu MEDIUM say (şu an sayılıyor — koru).
- **JSON onarımı** `clean_json_response`'a: ilk `{...}` bloğunu regex ile çek (kod bloğu yoksa da), trailing-comma temizle.
- **Model sağlık kontrolü** `/api/health`'e: seçili LLM+embedder'a 1'er mini çağrı, gecikmeleriyle raporla ("kurulum doğru mu" teşhisi için).

**Kabul kriteri:** `tests/test_resilience.py` — sahte LLM (bozuk JSON döndüren / hep hata fırlatan) ile query_aegis'in yine anlamlı yanıt (extractive dahil) döndürdüğünü test eder.

---

## 4. Model-bağımsız retrieval tabanı (Faz 5.3)

Motorun kalitesi modele değil kendine dayansın diye **model-gerektirmeyen** iyileştirmeler:

1. **BM25 + Türkçe-dostu eşleme**: `lexical_semantic_rerank`'teki saf kesişim yerine BM25 (IDF'li; saf Python, bağımlılıksız — chunk sayısı küçük). Token eşleme **karakter 3-gram Jaccard** ile yumuşatılır (eklemeli dillerde "arşivinden"≈"arşiv"; stemmer bağımlılığı istemiyoruz, dil-bağımsız kalır).
2. **Heatmap yoğunlaştırma**: heatmap `SCOPED_TOP_K`(30) chunk'tan kurulur (şu an 10); düğüm skoru = `max_chunk_skoru * (1 + 0.1*log2(eşleşen_chunk_sayısı))` — yoğun eşleşen bölüm tek şanslı chunk'tan ayrışır.
3. **Chunk-düzeyi sayfa atfı**: `_chunk_text` reflow'u `<!-- Page N -->` işaretlerini korusun; her chunk kendi gerçek sayfasını metadata'ya yazsın (şu an düğümün start_page'i — yaklaşık). Alıntılar gerçek sayfa olur.
4. **Tablo bütünlüğü**: chunker markdown tablo bloklarını (`|` ile başlayan ardışık satırlar) bölünmez birim saysın; tablo `CHUNK_SIZE_CHARS`'ı aşarsa başlık satırı her parçada tekrarlansın.

**Kabul kriteri:** birim testler (BM25 IDF sıralaması; 3-gram "arşivinden/arşiv" eşleşmesi; tablo bölünmezliği; chunk sayfa doğruluğu) + tez golden-set'inde regresyon yok.

---

## 5. Değerlendirme kiti — satış argümanının kanıtı (Faz 5.4)

`tests/benchmark_suite.py` genişletilir → **`aegis-bench`**:

1. Golden-set şemasına `expected_node_ids` (isteğe bağlı) eklenir → **üç metrik**: cevap doğruluğu (mevcut expect/forbid), retrieval isabeti (beklenen düğümden pasaj geldi mi), routing isabeti (descent hedefi doğru mu).
2. **Ablation modu**: aynı seti iki kez koşar — (a) tam motor, (b) `AEGIS_ABLATION=flat_rag` (descent+ağaç kapalı, yalnız global vektör top-k → sentez). Rapor: "Aegis vs saf RAG: doğruluk +X, isabet +Y". **Şirketin kendi belgesi + kendi modeliyle bu raporu üretebilmesi ürünün satış kanıtıdır.**
3. Rapora ortam bilgisi: parser adı, LLM, embedder, gecikme dağılımı (p50/p95).

**Kabul kriteri:** `python tests/benchmark_suite.py --ablation` iki modu koşup karşılaştırmalı Markdown raporu üretir.

---

## 6. Çok-belge + sohbet (Faz 5.5)

1. **Soru yoğunlaştırma**: `/api/query`'ye opsiyonel `history: [{role, content}]`; varsa tek ucuz LLM çağrısıyla bağımsız soruya çevrilir ("Peki o ne işe yarar?" → "Guardrail ne işe yarar?"). Yedek: history yoksa/çağrı patlarsa ham soru.
2. **Çapraz-belge routing**: `document_id` yerine opsiyonel `document_ids: [..]`. Descent'in sıfırıncı seviyesi belge seçimi olur: her belgenin kök özeti frontier gibi sunulur, LLM ilgili belge(ler)i seçer, sonra normal descent. Heatmap zaten `where document_id ∈ {...}` ile çoklu çalışabilir (Chroma `$in`).
3. UI: belge çoklu seçim + sohbet geçmişinin history olarak gönderilmesi.

**Kabul kriteri:** iki belge yüklüyken "X belgesindeki A ile Y belgesindeki B'yi karşılaştır" sorusu her iki belgeden pasajla yanıtlanır; takip sorusu bağlam korur.

---

## 7. Servisleşme + sertleştirme (Faz 5.6)

1. **Async**: endpoint'ler `async def` + `httpx.AsyncClient` (Ollama/OpenAI çağrıları); SQLite erişimi mevcut `_write_lock` + kısa işlemler ile kalabilir (aiosqlite'a geçiş opsiyonel).
2. **Güvenlik**: upload dosya adı `os.path.basename` + `uuid4` öneki (path traversal + çakışma); CORS varsayılanı `http://localhost:8501`; `MAX_UPLOAD_MB` sınırı.
3. **`UPLOAD_STATUS`**: TTL'li temizlik (bitmiş job'lar 1 saat sonra düşer).
4. **Paketleme**: `pyproject.toml` ile `aegis-rag` pip paketi; `aegis serve` (API), `aegis index <dosya>`, `aegis bench` konsol komutları. Docling/Chandra `extras` olarak: `pip install aegis-rag[docling]`.
5. **Şirket entegrasyon dokümanı** `docs/INTEGRATION.md`: "Kendi parser'ını 30 satırda yaz", "vLLM'ini bağla", "benchmark'ını koş" üç kısa rehber.

**Kabul kriteri:** temiz venv'de `pip install -e . && aegis serve` çalışır; path-traversal testi geçer; 2 eşzamanlı sorgu birbirini bloklamaz (async doğrulaması).

---

## 8. Uygulama sırası ve bağımlılıklar

| Sıra | Faz | Neden bu sırada |
|---|---|---|
| 1 | **5.1 Sözleşmeler** | Her şeyin temeli; saf refactor, davranış korunur |
| 2 | **5.3 Retrieval tabanı** | Model-bağımsız kalite; 5.4'ün ölçeceği şey |
| 3 | **5.2 Dayanıklılık** | Zayıf-model iddiası; 5.1'in LLM arayüzüne dayanır |
| 4 | **5.4 Değerlendirme kiti** | Kanıt üretir; sonraki her değişikliğin bekçisi |
| 5 | **5.5 Çok-belge/sohbet** | Ürün özelliği; çekirdek stabilken |
| 6 | **5.6 Servisleşme** | En son cila/paketleme |

## 9. Faz 6 — Frontier/Paper yolu (Faz 5 bittikten sonra)

Hedef: standart benchmark'larda (FinanceBench + QASPER benzeri yapı-ağırlıklı set + kendi Türkçe set) tamamen yerel, 16GB donanımda frontier'a yakın doğruluk; arXiv preprint + workshop/industry-track paper. İddia "PageIndex'i geçtik" DEĞİL, "frontier doğruluğunun %X'i sıfır bulut maliyetiyle" olmalıdır.

> **İLERLEME (2026-07-05):** ✅ 6.1 (dil-adaptif prompt'lar) · ✅ 6.3 (grounded-citation) ·
> 🟡 6.2 (benchmark harness) · 🟡 6.6 (ablation zinciri) — ikisinin de **kodu+testi tamam**,
> gerçek koşu sende (112 test geçiyor). **Faz 6'nın kod/offline parçaları BİTTİ.**
> **KALAN:** 6.2/6.6 gerçek koşu (FinanceBench/QASPER indir → `aegis bench --chain`),
> 6.4 tablo-üçlü embed (saf kod — ama önce ölç: darboğaz tablolar mı?),
> 6.5 ölçekleme eğrisi (4B/8B/14B/32B modeller), 6.7 ilgili-çalışma okuma/yazma.

1. ✅ **Dil-adaptif prompt'lar** (ön koşul): descent/sentez/özet/yoğunlaştırma/belge-seçim prompt'ları `src/engine/prompts.py`'de TR+EN toplandı; `config.LANG` ("tr"/"en") zorlar ya da "auto" sorgu/metin dilinden algılar (`detect_lang`, bağımsız sezgisel). TR şablonları birebir korundu → davranış değişmez. `AEGIS_LANG=en` benchmark için deterministik. Test: `tests/test_lang.py`.
2. 🟡 **Benchmark harness** (kod tamam, gerçek koşu sende): `src/eval/metrics.py` (deterministik EM/substring/token-F1, LLM-hakem YOK; Türkçe-güvenli normalize) + `src/eval/datasets.py` (FinanceBench + QASPER yükleyici → normalize `Record` → `to_golden_set`; QASPER full_text→markdown). `benchmark_suite.py` artık EM/F1/contains + p50/p95 + ortam bloğu raporlar; ablation F1 farkını da gösterir. Orkestratör `tools/build_golden_from_dataset.py` (belgeleri offline indeksler → golden_set.json). Test: `tests/test_eval.py` (fixture). **Sende kalan:** gerçek FinanceBench PDF'lerini indir / QASPER json'u ver → `build_golden_from_dataset.py` → `AEGIS_LANG=en aegis bench --ablation`.
3. ✅ **Grounded-citation doğrulayıcı** (deterministik, LLM'siz): `src/engine/grounding.py` — sentez cümlelerinin bağlam pasajlarıyla karakter n-gram örtüşmesi (`check_grounding` → supported_ratio; `filter_unsupported` → desteksiz cümle işaretle/düşür). Self-NLI geri GELMEDİ. Test: `tests/test_grounding.py`. (NOT: canlı endpoint'e bağlanmadı — paper değerlendirme aracı; streaming'de cevap sunucuda birleşmediğinden asimetri + kanıtlanmış yol korunur.)
4. **Tablo-QA güçlendirme**: tablo hücrelerini "satır başlığı | sütun başlığı | değer" üçlüsü olarak da embed et.
5. **Ölçekleme eğrisi deneyi**: aynı seti qwen3 4B/8B/14B/32B ile koş; "doğruluk vs model boyutu" grafiği (düz eğri = kaliteyi sistem taşıyor tezinin kanıtı).
6. 🟡 **Ablation zinciri** (kod tamam, gerçek koşu sende): `main.ABLATION_CHAIN` = `flat_rag` → `tree_only` → `dual` → `heat_prop` → `none`; `_ablation_flags` her kademede hangi mekanizmanın açık olduğunu belirler (heat_hints / dual_scope / heat_prop / abstract) ve tek çekirdek `_gather_doc_context` bunlara uyar. `aegis bench --chain` zinciri koşup **izole katkı tablosu** (Pass/EM/F1 + **Δ F1** + gecikme/p95) → `aegis_ablation_chain.md` üretir. Testler: `tests/test_ablation_chain.py` (12; zincir monotonluğu + çekirdeğin bayraklara uyumu). **RAM bilinçli dışarıda:** bellek ağırlıklı olarak model sunucusunda tutulur ve kademeler arasında değişmez → RAM eğrisi 6.5'in (ölçekleme) işi.
7. **İlgili çalışma zorunlu okuma**: RAPTOR (en yakın iş — özet-ağacı vs bizim gerçek-yapı ağacı ayrımı net yazılmalı), PageIndex, GraphRAG, Self-RAG, LongRAG.

**Genel kurallar (uygulayıcı için):**
- Her faz sonunda: tüm testler geçer + `git commit` (Türkçe mesaj, **Co-Authored-By trailer'ı KOYMA**) + **`CLAUDE.md`** (canlı mimari) ve **bu dosyanın ilerleme notu** güncellenir. `project_brain.md` Faz 1–4 arşividir, **güncellenmez**.
- Mevcut davranışı bozan hiçbir değişiklik testsiz girmez; şüphede tez PDF'i (`C:/Users/mete_/Desktop/Flight-risk-thesis.pdf`) ile `tools/compare_parsers.py` ve golden-set koşulur.
- Sabitler `src/config.py`'ye, `AEGIS_*` env override desteğiyle.
- Ollama'ya doğrudan `requests` çağrısı yalnız adaptörlerde kalır; core engine yalnız sözleşme arayüzlerini görür.
