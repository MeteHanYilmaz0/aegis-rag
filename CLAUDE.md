# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Proje Özeti

Aegis RAG; tamamen yerel (Ollama) çalışan, bulutsuz, gizlilik-öncelikli bir belge soru-cevap sistemidir. Klasik vektör-RAG'dan farkı, **çift hatlı (dual-pipeline)** mimaridir: bir **yapısal hat** (PDF'ten çıkarılan hiyerarşik başlık ağacı = PageIndex mantığı) ve bir **semantik hat** (ChromaDB vektör araması). LLM, akıl yürütmenin pahalı kısmını yapmak yerine, ağaç üzerinde *hangi düğümleri okuyacağına* yönlendirme (routing) yapar; ağır iş deterministik DB katmanına yıkılır.

İletişim dili Türkçe'dir (kod yorumları, prompt'lar, UI ve dokümanlar Türkçe).

**Aegis bir MOTOR'dur (Faz 5+):** Amaç, şirketlerin kendi parser'larını ve kendi local modellerini takıp kaliteyi orkestrasyonla almalarıdır. `src/contracts/` sözleşme katmanı: `BaseParser`+`RawNode` (parser), `BaseLLM` (ollama / openai_compat = vLLM/LM Studio/llama.cpp), `BaseEmbedder`. Core Engine somut parser/model adı bilmez; yalnız `get_llm()`/`get_embedder()`/parser registry'yi kullanır. Şirket parser'ı `config.PARSER="paket.modul:Sinif"` ile takılır. Tüm yol haritası + uygulama spec'i: `FAZ5_ENGINE_PLAN.md`.

## Çalıştırma Komutları

Tüm komutlar proje kök dizininden (`src/`'nin bulunduğu yer) çalıştırılır. Modüller `src.paket.modul` olarak import edildiğinden **çalışma dizini kök olmalıdır**.

```powershell
# Bağımlılıklar
pip install -r requirements.txt

# Ön koşul: Ollama çalışıyor olmalı + gerekli modeller çekilmiş olmalı
ollama pull qwen3:8b                  # LLM (navigasyon/routing/sentez) — varsayılan
ollama pull bge-m3                    # embedding modeli (ChromaDB) — çok dilli/Türkçe, varsayılan

# Backend (port 8002 — kod ve README her yerde 8002 kullanır)
python -m uvicorn src.backend.main:app --reload --port 8002

# UI (ayrı terminalde)
streamlit run src/ui/app.py          # http://localhost:8501

# Her şeyi tek tıkla (Windows): Ollama + backend + UI ayrı pencerelerde
run_aegis.bat

# Paket olarak (Faz 5.6): pip ile kur, konsol komutlarını kullan
pip install -e .                     # veya: pip install -e .[docling]
aegis serve                          # API (config.BACKEND_PORT, varsayılan 8002)
aegis index belge.pdf                # bir belgeyi offline indeksle (backend gerekmez)
aegis bench --ablation               # Aegis vs saf RAG raporu (backend ayakta olmalı)
```

### Test ve Benchmark
```powershell
python -m unittest tests.test_parser            # tüm parser testleri
python -m unittest tests.test_parser.TestTOCExtractor.test_extract_toc_tree_count   # tek test
python tests/benchmark_suite.py                 # golden-set değerlendirme (CANLI backend gerekir)
```
`benchmark_suite.py` artık **gerçek golden-set değerlendiricidir**: çalışan backend'e (`/api/query`) `tests/golden_set.json`'daki soruları sorar, cevabı `expect_any`/`forbid_any` ile kıyaslar, gecikme + politika + token ölçüp dürüst bir `aegis_benchmark_report.md` üretir. Önkoşul: backend ayakta + belgeler indekslenmiş + `golden_set.json` doğru `document_id`'lerle dolu.

**Son pasaj denetimi.** `src/engine/packing.py` üretimdeki `flat_rag` paketleyicisini barındırır. `src/eval/packed_evidence.py` aynı sınırı model çağırmadan ölçer; [girdi sözleşmesi](docs/packed-evidence.md).

**Değerlendirme kiti (Faz 6.2, `src/eval/`).** `metrics.py`: deterministik EM / substring / token-F1 (SQuAD-tarzı, Türkçe-güvenli normalize; **LLM-hakem YOK** — sonuçlar tekrar-üretilebilir). `datasets.py`: FinanceBench + QASPER yükleyicileri (ham dataset → normalize `Record` → `to_golden_set`; QASPER full_text→markdown). `benchmark_suite.py` EM/F1/contains + p50/p95 + ortam bloğu raporlar (ablation'da F1 farkı). `tools/build_golden_from_dataset.py` bir dataset'i **offline** indeksler + `golden_set.json` üretir; sonra `AEGIS_LANG=en aegis bench --ablation`. Testler: `tests/test_eval.py` (fixture, backend gerekmez).

## Mimari (Büyük Resim)

İstek akışını anlamak için 4 dosyayı birlikte okumak gerekir: `toc_extractor.py` (parse) → `db_manager.py` (depolama) → `main.py` (sorgu orkestrasyonu) → `app.py` (UI).

### Veri katmanı — iki depo birlikte (`src/database/db_manager.py`)
Tek bir `DBManager` hem SQLite'ı hem ChromaDB'yi yönetir. **Her belge ikisine birden yazılır:**
- **SQLite** (`db/aegis_rag.db`): `documents`, `toc_nodes` (hiyerarşik ağaç; her düğümde `summary`, `is_leaf`, `start_page`/`end_page`, `token_count`). Yapısal hattın kaynağı. Şema sürümü `SCHEMA_VERSION` (PRAGMA user_version); değişince tablolar düşürülür → yeniden indeksleme gerekir. WAL + `_write_lock` ile eşzamanlı yazma korunur. (`toc_links`/regex DAG **kaldırıldı**.)
- **ChromaDB** (`db/chroma_db/`): **içerik taşıyan** düğümlerin içerikleri `\n\n` ile paragraflara bölünüp gömülür; metadata `node_id`/`path`/`heading`/`start_page` taşır. Embedding'ler `OllamaEmbedder` ile elle hesaplanıp Chroma'ya verilir (koleksiyonun kendi embedding fonksiyonu yok). **İki hat `node_id` üzerinden kesişir** (heatmap bu eşlemeyle çizilir; scoped arama `node_id ∈ {...}` ile yaprağa daraltılır).
- `OllamaEmbedder` **fail-fast**'tir (Ollama yoksa hata fırlatır, sessiz fallback yok). Varsayılan embedding **`bge-m3`** (çok dilli/Türkçe, 1024d, ön-ek istemez); nomic seçilirse `search_document:`/`search_query:` ön-eki uygular. Koleksiyon metadata'sında `embed_model` tutulur; model değişince (boyut farkı) koleksiyon otomatik yeniden oluşturulur → yeniden indeksleme gerekir.

### Parse katmanı (`src/parser/toc_extractor.py`)
**Katmanlı parser** (`config.PARSER`: `auto`/`pymupdf`/`docling`/`chandra`): `extract_tree` önce gömülü TOC'u dener, yoksa `_parse_content` ile içerik-tabanlı parser'a gider. `auto`/`docling` modunda **Docling** (`_try_docling`, layout-model, alt-bölüm çözünürlüğü; `pip install docling` gerekir) denenir; kurulu değil/başarısızsa **PyMuPDF sezgisel** yola **fail-safe** düşülür ("16GB'da çalışır" vaadi korunur). Docling, belgeyi Markdown'a çevirip `extract_toc_tree`'ye verir (tüm ağaç mantığı ortak; v1'de sayfa atfı bölüm-seviyesinde).

Üst giriş noktası `extract_tree(pdf_path)`: gömülü TOC/yer imini **yalnız güvenilirse** kullanır (`_bookmarks_usable`: ≥3 giriş VE en büyük bölüm belgenin ≤%25'i — slayt destelerindeki seyrek/yanlış-yerleşmiş yer imleri içerik kaymasına yol açtığından elenir), aksi halde sezgisel yola düşer (`convert_pdf_to_markdown` → `extract_toc_tree`). Başlık tespiti **satır seviyesinde** ve **slayt-duyarlıdır**: mutlak font eşiği (kitap) + **sayfa-içi göreceli oran** (`size/page_body ≥ 1.18`, slaytlarda gövde font globalde büyük olduğu için şart) + kalın + numaralandırma; kısa ve cümle noktalamasıyla bitmeyen satırlar. Tüm yollar `finalize_tree` ile sonlanır: **derinlik katlama** (`MAX_TREE_DEPTH`) + **`is_leaf`**. `.md/.txt` için `extract_toc_tree` + `finalize_tree` ayrı çağrılır.

### Sorgu orkestrasyonu — recursive descent (`src/backend/main.py`, `/api/query`, Faz 3)
Bu, sistemin kalbidir ve sırayla çalışır:
1. **Heatmap (global çift-hat)**: ChromaDB top-k → `lexical_semantic_rerank` (0.6·cosine + 0.4·kelime çakışması) → düğüm başına `hybrid_score`. UI ısı haritası + descent ipucu olarak kullanılır.
2. **Recursive descent** (`run_recursive_descent`): kök çocuklarından başlayıp seviye seviye iner. Her turda frontier düğümleri (başlık + **özet** + ısı) LLM'e sunulur; LLM JSON döndürür: `select` (doğrudan oku), `descend` (alt-başlığına in), `confidence`. İç düğüm `descend`, yaprak `select`/hedef olur. `MAX_DESCENT_CALLS` ve `_cap_frontier` (geniş seviyelerde ısıya göre budama) ile sınırlı. Hedef yoksa veya `confidence==LOW` → fallback.
3. **Context Economy**: `TOKEN_BUDGET` katı bütçe. (a) Hedef düğümlerin **özetleri** (listeleme/genel-bakış için), (b) **yaprak-içi scoped arama**: `query_chroma(node_ids=alt-ağaç)` ile seçilen kapsam İÇİNDE pasajlar. Fallback'te tüm belge üzerinde global reranked pasajlar.
4. **Sentez**: LLM yalnız bağlamla, **alıntılı** (bölüm yolu/sayfa) ve "yoksa belirt" kuralıyla cevap üretir. (Self-NLI **kaldırıldı** — testlerde güvenilmez çıktı; yerini grounding/alıntı aldı.)

Yanıt; `answer` + `trace` (UI'da "Tree Trace") + `heatmap_scores` + `selected_node_ids` (hedef düğümler) + `execution_policy` (`Recursive Descent`/`Semantik Fallback`) + `fallback_triggered` döner. Descent yardımcıları için testler: `tests/test_descent.py`.

**Çok-belge + sohbet (Faz 5.5).** `/api/query` iki opsiyonel alan alır: `history` (önceki sohbet turları) ve `document_ids` (çapraz-belge). Tek-belge çekirdeği `_gather_doc_context`'e indirildi; `_build_query_context` (tek belge) ve `_build_multi_doc_context` (çok belge) bu ortak çekirdeği paylaşır (davranış korunur, drift yok). Akış (`_prepare_context`): (1) **soru yoğunlaştırma** — `history` varsa tek ucuz LLM çağrısıyla takip sorusu bağımsız soruya çevrilir (`_condense_question`; çağrı patlarsa ham soru); (2) `document_ids` >1 ise **belge seçimi** sıfırıncı seviyesi (`_select_documents`: her belgenin kök-özeti frontier, LLM ilgili belgeleri seçer, yedek: tümü) → seçilen her belge için `_gather_doc_context` **bölünmüş bütçeyle** koşulur, bloklar belge adıyla etiketlenip birleştirilir → tek sentez. Testler: `tests/test_multidoc.py` (sahte LLM+DB; yoğunlaştırma/seçim/tek+çok belge uçtan uca). **Tuzak:** `node_id`'ler belge-içidir (belgeler arası çakışır) — bu yüzden scoped arama belge başına yapılır ve çok-belge modunda UI ısı/seçim vurgusu bilinçli boş döner.

### UI (`src/ui/app.py`)
Tek dosyalık Streamlit. Sol sütun: ısı haritalı/seçili-düğüm vurgulu TOC ağacı. Sağ sütun: sohbet + dashboard rozetleri (policy/token/fallback) + Tree Trace expander. Yükleme, backend'in `BackgroundTasks` job'ını başlatıp `progress/{job_id}`'i 0.5sn aralıkla **bloklayarak poll eder** (timeout yok). Backend URL sabit: `http://127.0.0.1:8002`.

## Önemli Notlar / Tuzaklar

- **Port**: Kod ve README her yerde **8002** kullanır (`app.py`, `run_aegis.bat`, `config.BACKEND_PORT`). `127.0.0.1` bilinçli olarak `localhost` yerine sabitlenmiştir (IPv6 çakışması geçmişi — bkz. `project_brain.md`).
- **Dokümantasyon sorumlulukları (kim neyi tutar):** `CLAUDE.md` = **canlı** mimari/komut/tuzak referansı (mimari değişiklikte BURASI güncellenir). `FAZ5_ENGINE_PLAN.md` = Faz 5–6 iş planı + faz ilerleme notları. **`project_brain.md` = Faz 1–4 TARİHSEL ARŞİVİ; artık güncellenmez** (2026-06-30'da donduruldu) — yalnız eski tasarım kararlarının gerekçesi için okunur (IPv6/`127.0.0.1`, cosine geçişi, parser hizalama hataları vb.). Yeni değişiklikleri oraya İŞLEME.
- **Git**: Proje artık versiyon kontrolündedir (`main` dalı; uzak depo `github.com/MeteHanYilmaz0/aegis-rag`, private). Her faz kendi commit'iyle kapanır. **Commit mesajlarına `Co-Authored-By` trailer'ı EKLENMEZ** (kullanıcı tercihi). Tarihçe notu: git öncesinde kök ve `aegis-rag/` altında ayrışmış kopyalar oluşmuştu (temizlendi).
- **Eşzamanlılık (Faz 5.6)**: Sorgu endpoint'leri bilinçli **sync `def`**'tir → FastAPI onları thread havuzunda koşar, 2 eşzamanlı sorgu birbirini bloklamaz (yavaş kısım = LLM çağrıları paraleldir). Tam-async httpx'e geçiş **bilinçli reddedildi** (LLM yığınına yayılan riskli yeniden-yazım, canlı-model olmadan doğrulanamaz). Upload async'tir (`await file.read()`). `DBManager` tek SQLite bağlantısını (`check_same_thread=False`) paylaşır; kısa okuma/yazmalar + `_write_lock` ile idare edilir (plan gereği aiosqlite ertelendi).
- **Sağlayıcı-duyarlı kapı (Faz 5.6)**: `check_ollama_status`/`/api/health` yalnız `LLM_PROVIDER=ollama`'da `/api/tags` kontrolü yapar; `openai_compat`'ta (vLLM/LM Studio) kapı atlanır (aksi halde Ollama çalışmasa bile sağlıklı kurulum 503 alırdı = motor iddiasının ihlali). Çökmeler dayanıklılık merdiveni + extractive yedekle karşılanır.
- **Yükleme güvenliği (Faz 5.6)**: dosya adı `_sanitize_display_name` ile path-traversal'a karşı temizlenir (yalnız taban ad; DB'de `filename`), diske uuid-önekli `stored_name` ile yazılır (çakışma yok), DB satırı **id ile** güncellenir. `MAX_UPLOAD_MB` sınırı + `UPLOAD_STATUS` TTL temizliği (`_prune_upload_status`). CORS varsayılanı yerel UI origin'leri (`AEGIS_CORS_ORIGINS`).
- **Paketleme (Faz 5.6)**: `pyproject.toml` → `pip install -e .` + `aegis serve|index|bench` konsol komutları (`src/cli.py`). `src/` PEP 420 namespace paketi (init yok). Docling `extras`: `pip install -e .[docling]`. Şirket entegrasyon rehberi: `docs/INTEGRATION.md`.
- **Sabitler `src/config.py`'de toplanmıştır** (model adları, token bütçesi, rerank ağırlıkları, top_k, timeout'lar, ağaç parametreleri). `AEGIS_*` ortam değişkenleriyle ezilebilir. Yeni sabit eklerken buraya koy. Varsayılan LLM `qwen3:8b` (thinking kapalı — `config.LLM_THINKING`).
- **Embedding:** `db_manager.OllamaEmbedder` fail-fast (Ollama yoksa sessizce yedeklenmez, hata fırlatır) ve nomic için `search_query:`/`search_document:` ön-eki uygular. ChromaDB koleksiyonu **cosine** uzaylıdır; eski L2 koleksiyon bulunursa otomatik yeniden oluşturulur (belgeleri yeniden indekslemek gerekir).
- **Dil-adaptif prompt'lar (Faz 6.1)**: Tüm LLM prompt'ları (descent/sentez/özet/yoğunlaştırma/belge-seçim) `src/engine/prompts.py`'de TR+EN toplanır. `config.LANG` ("tr"/"en") zorlar; "auto" (varsayılan) sorgu/metin dilinden algılar (`detect_lang`: Türkçe harf + işlev sözcüğü sinyali; belirsizde `tr`). Sentez yanıt dili sorgu diline uyar (İngilizce belge→İngilizce cevap). `main.py`/`db_manager.py` bu modüle delege eder; TR şablonları birebir korundu. Benchmark için `AEGIS_LANG=en`.
- **Ablation zinciri (Faz 6.6)**: `main.ABLATION_CHAIN` = `flat_rag` → `tree_only` → `dual` → `heat_prop` → `none`(tam). `_ablation_flags(mode)` her kademede açık mekanizmaları verir (`heat_hints`/`dual_scope`/`heat_prop`/`abstract`); tek çekirdek `_gather_doc_context` bunlara uyar, `QueryRequest.ablation` per-istek geçer. `aegis bench --chain` → izole katkı tablosu (Δ F1) `aegis_ablation_chain.md`. Yanıt meta'sında `ablation` alanı hangi kademede koşulduğunu söyler. RAM bilinçli ölçülmez (model sunucusunda, kademeler arası sabit).
- **Grounded-citation (Faz 6.3)**: `src/engine/grounding.py` — deterministik/LLM'siz doğrulayıcı; sentez cümlelerinin bağlam pasajlarıyla karakter n-gram örtüşmesi (`check_grounding`→supported_ratio, `filter_unsupported`→işaretle/düşür). **Self-NLI geri gelmedi** (güvenilmezdi). Paper değerlendirme aracı — canlı endpoint'e bağlı değil.
