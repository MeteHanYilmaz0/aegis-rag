"""
Aegis RAG merkezi yapılandırması.

Tüm sabitler burada toplanır; mimari model-agnostiktir (Qwen/Llama/Gemma fark etmez,
tek satır değişir). Değerler `AEGIS_*` ortam değişkenleriyle ezilebilir.
"""
import os


# --- Servis adresleri ---
# localhost yerine kararlı IPv4 (IPv6 çakışması geçmişi — bkz. project_brain.md Hata 1).
OLLAMA_URL = os.getenv("AEGIS_OLLAMA_URL", "http://127.0.0.1:11434")
BACKEND_HOST = os.getenv("AEGIS_BACKEND_HOST", "127.0.0.1")
BACKEND_PORT = int(os.getenv("AEGIS_BACKEND_PORT", "8002"))
BACKEND_URL = f"http://{BACKEND_HOST}:{BACKEND_PORT}"

# --- Modeller ---
LLM_MODEL = os.getenv("AEGIS_LLM_MODEL", "qwen3:8b")            # navigasyon + sentez
SUMMARY_MODEL = os.getenv("AEGIS_SUMMARY_MODEL", "qwen3:8b")    # düğüm özetleri (offline)
EMBED_MODEL = os.getenv("AEGIS_EMBED_MODEL", "bge-m3")  # çok dilli/Türkçe güçlü; alt: nomic-embed-text

# --- Sağlayıcılar (model-agnostiklik) ---
# LLM/Embedder somut sunucudan soyutlanır. "ollama" veya "openai_compat" (vLLM, LM Studio,
# llama.cpp gibi OpenAI-uyumlu local endpoint). Şirket kendi local modelini böyle takar.
LLM_PROVIDER = os.getenv("AEGIS_LLM_PROVIDER", "ollama")
LLM_BASE_URL = os.getenv("AEGIS_LLM_BASE_URL", OLLAMA_URL)      # openai_compat için http://host:port/v1
LLM_API_KEY = os.getenv("AEGIS_LLM_API_KEY", "not-needed")      # local sunucular genelde anahtar istemez
EMBED_PROVIDER = os.getenv("AEGIS_EMBED_PROVIDER", "ollama")
EMBED_BASE_URL = os.getenv("AEGIS_EMBED_BASE_URL", OLLAMA_URL)
EMBED_API_KEY = os.getenv("AEGIS_EMBED_API_KEY", "not-needed")

# Parser katmanı: "auto" (gömülü TOC → Docling varsa → PyMuPDF), "pymupdf" (hızlı,
# bağımlılıksız), "docling" (layout-model, alt-bölüm çözünürlüğü; opsiyonel paket),
# "chandra" (taranmış/el-yazısı; opsiyonel). Docling/Chandra yoksa otomatik PyMuPDF'e düşer.
PARSER = os.getenv("AEGIS_PARSER", "auto")
# Docling layout modeli büyük PDF'lerde belleği kümülatif tüketir (16GB'da ~22. sayfada
# std::bad_alloc). PDF parça parça dönüştürülür → tepe bellek sınırlı kalır.
DOCLING_BATCH_PAGES = int(os.getenv("AEGIS_DOCLING_BATCH_PAGES", "10"))

# Düğüm özetleri: True ise indekslemede her düğüm için LLM özeti üretilir (navigasyon
# kalitesini artırır ama indekslemeyi yavaşlatır). False ise hızlı çıkarımsal (ilk N cümle)
# özet kullanılır. LLM çağrısı başarısız olursa otomatik çıkarımsal özete düşülür.
USE_LLM_SUMMARIES = os.getenv("AEGIS_USE_LLM_SUMMARIES", "true").lower() == "true"

# Thinking modelleri (qwen3 vb.) düşünce çıktısını JSON/sentez yanıtına sızdırmasın.
LLM_THINKING = False

# Sentez sıcaklığı. Descent/yoğunlaştırma/belge-seçim zaten 0.0'dır; sentez de 0.0 olmalı çünkü
# (a) benchmark TEKRAR-ÜRETİLEBİLİR olmalı — aksi halde EM/F1 koşudan koşuya oynar ve ablation
# Δ'sı gürültüye karışır, (b) bağlama-sadık alıntılı cevapta yaratıcılık istenmez (halüsinasyon ↓).
SYNTHESIS_TEMPERATURE = float(os.getenv("AEGIS_SYNTHESIS_TEMPERATURE", "0.0"))

# Prompt dili (Faz 6.1 — İngilizce benchmark ön koşulu): "auto" (sorgu/metin dilinden
# algıla), "tr" veya "en". Benchmark koşusunda AEGIS_LANG=en ile deterministik zorlanır.
LANG = os.getenv("AEGIS_LANG", "auto")

# --- ChromaDB / Retrieval ---
CHROMA_COLLECTION = "aegis_rag_chunks"
SEMANTIC_TOP_K = 10        # ChromaDB ham aday sayısı (global heatmap)
SCOPED_TOP_K = 30          # yaprak-içi/kapsam-içi arama ham aday (büyük yapraklarda recall)
RERANK_TOP_K = 5           # heatmap için tutulan düğüm sayısı
CONTEXT_PASSAGES = 10      # sentezе beslenen pasaj sayısı (hız/recall dengesi; 12→10)
SUMMARY_WORKERS = 4        # indekslemede özetleri paralel üret (bounded thread havuzu)
RERANK_COSINE_WEIGHT = 0.6   # dış karışım: kosinüs (semantik) ağırlığı
RERANK_LEXICAL_WEIGHT = 0.4  # dış karışım: lexical (BM25+ngram) ağırlığı
# Lexical hat (model-bağımsız): BM25 IDF'li + karakter 3-gram (Türkçe ekleri stemmer'sız çözer).
BM25_K1 = 1.5
BM25_B = 0.75
LEXICAL_BM25_WEIGHT = 0.6    # lexical iç karışım: BM25 payı
LEXICAL_NGRAM_WEIGHT = 0.4   # lexical iç karışım: karakter n-gram payı
LEXICAL_NGRAM_N = 3

# --- Bağlam ekonomisi ---
TOKEN_BUDGET = 4000
TOKEN_PER_WORD = 1.35      # Türkçe yaklaşık token/kelime oranı

# --- Chunking (embedding birimleri) ---
# PDF satır-kırılması ham metni ~90 karakterlik parçalara böler ve cümleleri/bilgileri
# parçalar (kesin bilgi retrieve edilemez). Cümle-duyarlı + örtüşmeli sabit-boy chunk.
CHUNK_SIZE_CHARS = 700
CHUNK_OVERLAP_CHARS = 150

# --- Ağaç navigasyonu ---
MAX_TREE_DEPTH = 6
MAX_LEAVES = 3
MAX_DESCENT_CALLS = 8
# Düz/küçük ağaçta (bu eşiğin altında düğüm) recursive descent atlanır; doğrudan
# ısı-kapsamlı aramaya geçilir (boşa LLM çağrısını önler — model-agnostik hız).
# Benchmark'ta AEGIS_DESCENT_MIN_NODES=0 ile her belgede descent zorlanır; aksi halde küçük/düz
# ağaçlı belgelerde (örn. QASPER makaleleri) ağaç mekanizması hiç çalışmaz ve ablation zinciri
# "ağaç katkısı 0" diye YANLIŞ sonuç verir (mekanizma kötü değil, hiç koşmadı). Üretimde 25 (hız).
DESCENT_MIN_NODES = int(os.getenv("AEGIS_DESCENT_MIN_NODES", "25"))

# Ablation (değerlendirme): "none" = tam motor; "flat_rag" = ağaç/descent kapalı, yalnız
# global vektör top-k → sentez (saf RAG). Aegis vs saf RAG farkını ölçmek için (paper).
ABLATION = os.getenv("AEGIS_ABLATION", "none")

# Grounded-citation doğrulayıcı (Faz 6.3, deterministik/LLM'siz): bir sentez cümlesi, bağlam
# pasajlarıyla karakter n-gram örtüşmesi bu eşiğin altındaysa "desteksiz" işaretlenir. Self-NLI
# GERİ GELMEZ (testlerde güvenilmezdi) — bu tamamen deterministik bir değerlendirme aracıdır.
GROUNDING_MIN_OVERLAP = float(os.getenv("AEGIS_GROUNDING_MIN_OVERLAP", "0.5"))

# Retrieval-recall (Faz 6.2 düzeltme): altın kanıt paragrafının karakter n-gram'larının bu oranı
# bağlamda geçiyorsa "bulundu" sayılır. Cevap-F1'den bağımsız, tezi ("yapı doğru yeri bulur")
# doğrudan ölçen deterministik metrik. 0.5 = paragrafın en az yarısı retrieve edilmiş.
EVIDENCE_MATCH_THRESHOLD = float(os.getenv("AEGIS_EVIDENCE_MATCH_THRESHOLD", "0.5"))

# --- Zaman aşımları (saniye) ---
OLLAMA_HEALTH_TIMEOUT = 2.5
OLLAMA_GENERATE_TIMEOUT = 60
EMBED_TIMEOUT = 30

# Modelleri RAM'de sıcak tut (bge-m3 ↔ qwen3 takası/yeniden-yükleme thrashing'ini azaltır).
# 16GB'da iki model birlikte sığmazsa Ollama yine takas eder; o durumda kısalt veya -1 dene.
OLLAMA_KEEP_ALIVE = os.getenv("AEGIS_OLLAMA_KEEP_ALIVE", "30m")

# --- Servis / sertleştirme (Faz 5.6) ---
# CORS izinli origin(ler); virgülle ayrılır. "*" tümüne izin verir (yalnız güvenli/yerel ağda).
# Varsayılan yalnız yerel Streamlit UI. allow_credentials ile "*" tarayıcıda geçersizdir; bu
# yüzden açık origin listesi hem güvenli hem doğru.
CORS_ORIGINS = os.getenv("AEGIS_CORS_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501")
# Yükleme boyut sınırı (path-traversal sanitize ile birlikte temel sertleştirme).
MAX_UPLOAD_MB = int(os.getenv("AEGIS_MAX_UPLOAD_MB", "100"))
# Bitmiş (completed/failed) yükleme durumları bu süre sonra bellekten düşer (TTL, saniye).
UPLOAD_STATUS_TTL_S = int(os.getenv("AEGIS_UPLOAD_STATUS_TTL_S", "3600"))
