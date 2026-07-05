# Aegis Entegrasyon Rehberi

Aegis bir **motor**dur: kendi parser'ını ve kendi yerel modelini takarsın, kaliteyi
orkestrasyon (çift-hat + recursive descent + token bütçesi + alıntılı sentez) sağlar.
Çekirdek motor hiçbir somut parser/model adı bilmez — yalnız `src/contracts/` sözleşmelerini.

Kurulum:

```bash
pip install -e .            # veya: pip install -e .[docling]
aegis serve                 # API (config.BACKEND_PORT, varsayılan 8002)
aegis index belge.pdf       # bir belgeyi offline indeksle
aegis bench --ablation      # Aegis vs saf RAG karşılaştırma raporu (backend ayakta olmalı)
```

---

## 1. Kendi parser'ını 30 satırda yaz

Parser'ın tek görevi: belgeyi **`RawNode` listesine** çevirmek (başlık + seviye + içerik +
opsiyonel sayfa). id/parent/path üretimi, derinlik katlama, `is_leaf`, chunking ve embedding
motorun işidir.

```python
# acme_parser.py
from src.contracts.parser import BaseParser, RawNode

class AcmeParser(BaseParser):
    name = "acme"

    def supports(self, file_path: str) -> bool:
        return file_path.lower().endswith((".pdf", ".xml"))

    def parse(self, file_path: str, progress_cb=None) -> list[RawNode]:
        # ... kendi çıkarım mantığın ...  (başlık bulunamazsa BOŞ liste döndür → fail-safe zincir)
        return [
            RawNode(heading="Giriş", level=1, content="...", start_page=1),
            RawNode(heading="Yöntem", level=1, content="..."),
            RawNode(heading="Veri Kaynakları", level=2, content="...", start_page=4),
        ]
```

Takmak için tek satır — kod değişmez:

```bash
export AEGIS_PARSER="acme_parser:AcmeParser"     # "modul:Sinif" biçimi dinamik import edilir
aegis index belge.pdf
```

`level` dizisinden hiyerarşiyi motor kurar (stack ile parent/path). `content` boş bırakılan
düğümler navigasyon tabelası (özet) olur; içerik taşıyanlar vektörlenir.

---

## 2. Kendi yerel modelini bağla (vLLM / LM Studio / llama.cpp)

Aegis iki sağlayıcı bilir: `ollama` (varsayılan) ve `openai_compat` (herhangi bir
OpenAI-uyumlu `/v1` local endpoint). Ek SDK yok; yalnız `requests`.

**vLLM örneği:**

```bash
# vLLM sunucun: http://localhost:8000/v1
export AEGIS_LLM_PROVIDER=openai_compat
export AEGIS_LLM_BASE_URL=http://localhost:8000/v1
export AEGIS_LLM_MODEL=meta-llama/Llama-3.1-8B-Instruct
export AEGIS_LLM_API_KEY=not-needed          # local sunucular genelde anahtar istemez

# Embedder'ı da openai-uyumlu bir endpoint'e verebilirsin:
export AEGIS_EMBED_PROVIDER=openai_compat
export AEGIS_EMBED_BASE_URL=http://localhost:8000/v1
export AEGIS_EMBED_MODEL=BAAI/bge-m3

aegis serve
```

Sağlayıcı `openai_compat` iken Ollama'nın çalışması **gerekmez**; sorgu kapısı
sağlayıcı-duyarlıdır. Kurulumu doğrulamak için: `GET /api/health/probe` (LLM + embedder'a
birer mini çağrı + gecikme). Zayıf model taksan bile sistem çalışır — her LLM adımının
deterministik yedeği vardır (JSON onarımı, çıkarımsal özet, extractive cevap).

Şirket kendi sağlayıcısını yazmak isterse: `src/contracts/llm.py:BaseLLM` (`generate` +
`generate_stream`) ve `src/contracts/embedder.py:BaseEmbedder`'ı uygular.

---

## 3. Kendi benchmark'ını koş (satış kanıtı)

`tests/golden_set.json`'a kendi soru + `document_id` + `expect_any`/`forbid_any`
(opsiyonel `expected_node_ids`) ekle, sonra:

```bash
aegis serve                      # ayrı terminalde
aegis bench --ablation
```

`--ablation` aynı seti iki kez koşar: (a) tam motor, (b) `flat_rag` (ağaç/descent kapalı,
saf vektör RAG) ve farkı raporlar — **"Aegis vs saf RAG: doğruluk +X, isabet +Y"**.
Rapor ortam bilgisini (parser, LLM, embedder, gecikme p50/p95) de içerir.

---

## Ayar özeti (`AEGIS_*` ortam değişkenleri)

| Değişken | Varsayılan | Açıklama |
|---|---|---|
| `AEGIS_PARSER` | `auto` | `auto`/`pymupdf`/`docling` veya `modul:Sinif` |
| `AEGIS_LLM_PROVIDER` | `ollama` | `ollama` \| `openai_compat` |
| `AEGIS_LLM_BASE_URL` | Ollama URL | openai_compat için `http://host:port/v1` |
| `AEGIS_LLM_MODEL` | `qwen3:8b` | navigasyon + sentez modeli |
| `AEGIS_EMBED_PROVIDER` | `ollama` | `ollama` \| `openai_compat` |
| `AEGIS_EMBED_MODEL` | `bge-m3` | embedding modeli |
| `AEGIS_CORS_ORIGINS` | yerel UI | virgülle ayrılmış origin listesi (`*` = tümü) |
| `AEGIS_MAX_UPLOAD_MB` | `100` | yükleme boyut sınırı |

Tüm sabitler: `src/config.py`.
