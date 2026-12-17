# Aegis RAG — Yerel Çift Hatlı Belge Zekâsı

Aegis RAG; tamamen **yerel donanımda** (Ollama) çalışan, bulutsuz, gizlilik-öncelikli bir belge soru-cevap sistemidir. Veriler bilgisayardan çıkmaz.

Klasik "her şeyi vektöre göm, top-k getir" RAG'ından farkı **çift hatlı (dual-pipeline)** mimarisidir:

- **Yapısal hat** — PDF'ten çıkarılan **hiyerarşik başlık ağacı** (PageIndex mantığı). LLM, ağaçta *hangi bölümü okuyacağına* yönlendirme (recursive descent) yapar.
- **Semantik hat** — ChromaDB vektör araması; seçilen bölümün **içinde** ince pasaj bulur.

İki hat **kesişir**: ağaç "NEREDE"yi (kaba navigasyon), vektör "TAM CÜMLE"yi (yaprak-içi arama) çözer. Böylece sistem, ağır akıl yürütmeyi pahalı LLM yerine deterministik DB/yapı katmanına yıkar — bu sayede **mütevazı yerel modellerle (8B) bile** iyi sonuç verir.

## CPU ile hızlı başlangıç: Türkçe kanıt pilotu

Ollama'yı veya uygulama bağımlılıklarını kurmadan önce, Python ile depo
kökünden mevcut pilotu çalıştırabilirsiniz:

```bash
python -S -B -m experiments.turkish_evidence_pilot
```

Pilot CPU'da çalışır; ek paket, model, API anahtarı, ağ bağlantısı veya PDF
gerektirmez. İki kurgusal Türkçe belge ve sekiz soru kullanır. Doğru belge
önceden verilir; deney belgeler arası aramayı veya cevap üretimini değil,
işaretli kanıt pasajlarının bağlama sığıp sığmadığını karşılaştırır.

- **Sabit bütçe:** Her denemede 3 pasaj, toplam 60 kelime (model tokenı değil).
- **Örnek sonuç:** `summary.all_answerable` içindeki belge bazlı sayılar
  toplandığında, sekiz sentetik soruda düz seçim 8/8, komşuluk ve başlık ağacı
  ayrı ayrı 6/8 tam kanıt paketler. Bu, genel sıralama, model doğruluğu veya
  üretim performansı ölçümü değildir.
- **Veri özeti:** JSON çıktısındaki `fixture_sha256`, okunan veri dosyasının
  SHA-256 özetidir. Depodaki LF satır sonları korunursa beklenen değer
  `77be122ea5de1a9ead98eecde43b3b4b89256d40eb0fcdd96315025a2d594d30`.
  Git satır sonlarını dönüştürürse özet değişebilir.

İsteğe bağlı, yine CPU'da hedefli testler:

```bash
python -S -B -m unittest tests.test_turkish_evidence_pilot tests.test_rerank
```

[Yöntem, tüm kollar ve sınırlar](experiments/README.md) ·
[Pinli pilot kaynak revizyonu](https://github.com/MeteHanYilmaz0/aegis-rag/tree/82a336cdfc06c18a556830a6a4ab69e6007bbd95).

## Özellikler
- **%100 yerel ve gizli** — hiçbir veri dışarı çıkmaz.
- **Recursive descent navigasyon** — büyük belgelerde LLM'i yormadan doğru bölüme iniş.
- **Çift-hat kesişimi** — yapısal yönlendirme + ısı-haritası vektör sinyali birlikte (biri yanılırsa diğeri telafi eder).
- **Alıntılı cevaplar** — her yanıt bölüm yolu/sayfa atfı verir; bağlamda yoksa "bilgi yok" der (uydurmaz).
- **Şeffaflık** — "Tree Trace" ile descent kararları + ısı haritası UI'da görünür.
- **Streaming yanıt** — cevap token-token akar.

## Mimari (özet)
```
İNDEKSLEME:  Belge → Parser (hiyerarşik ağaç + LLM özet) → cümle-duyarlı chunk
             → SQLite (ağaç) + ChromaDB (bge-m3, cosine, yalnız içerik düğümleri)
SORGU:       Soru → ısı haritası → recursive descent → çift-hat kapsam
             → kapsam-içi pasaj araması → alıntılı sentez (streaming)
```
Ayrıntılı tasarım ve kararlar: [`project_brain.md`](project_brain.md) §6 ve [`CLAUDE.md`](CLAUDE.md).

## Kurulum ve Çalıştırma

### 1. Bağımlılıklar
```bash
pip install -r requirements.txt
```

### 2. Ollama + modeller
[Ollama](https://ollama.com)'yı kurup gerekli modelleri çekin:
```bash
ollama pull qwen3:8b        # LLM (navigasyon + sentez)
ollama pull bge-m3          # embedding (çok dilli/Türkçe)
```

**Opsiyonel — daha iyi alt-bölüm çözünürlüğü (Faz 4):** `pip install docling`. Layout-model tabanlı parser, gövde alt-başlıklarını (3.7 vb.) ayrı düğüm yapar. Ağırdır; kurulmazsa sistem PyMuPDF'e düşer (fail-safe).

### 3. Başlatma (port 8002)
```bash
# Backend
python -m uvicorn src.backend.main:app --reload --port 8002
# Arayüz (ayrı terminal)
streamlit run src/ui/app.py        # http://localhost:8501
```
Windows'ta tek tıkla: **`run_aegis.bat`** (Ollama + backend + UI).

## Test ve Değerlendirme
```bash
python -m unittest discover tests          # birim testler (parser/chunking/descent)
python tests/benchmark_suite.py            # golden-set değerlendirme (canlı backend gerekir)
```

## Yapılandırma
Tüm sabitler [`src/config.py`](src/config.py)'de toplanmıştır (model adları, token bütçesi, chunk boyutu, top_k, timeout'lar). `AEGIS_*` ortam değişkenleriyle ezilebilir; mimari model-agnostiktir.

## Yol Haritası
- **Faz 4:** Katmanlı parser (Docling) ile alt-bölüm çözünürlüğü; Chandra opsiyonel "en iyi kat".
