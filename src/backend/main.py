import os
import re
import math
import json
import time
import shutil
import tempfile
import requests
import uuid
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List, Dict, Any, Optional

from src import config
from src.parser.toc_extractor import TOCExtractor
from src.database.db_manager import DBManager
from src.contracts.llm import get_llm, strip_think
from src.engine.rerank import rerank as engine_rerank
from src.engine import prompts

app = FastAPI(title="Aegis RAG API", description="Frontier Systems-Oriented Hybrid RAG Backend with Context Economy and Execution Policy")

# In-memory progress tracking for document uploads (job_id → durum sözlüğü + _finished_at TTL için)
UPLOAD_STATUS = {}

# CORS izinleri: varsayılan yalnız yerel UI (config'ten; "*" yalnız açıkça istenirse).
_cors_origins = (["*"] if config.CORS_ORIGINS.strip() == "*"
                 else [o.strip() for o in config.CORS_ORIGINS.split(",") if o.strip()])
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Veritabanı yöneticisini başlat
db_manager = DBManager()

# Ollama API URL
OLLAMA_URL = config.OLLAMA_URL

class QueryRequest(BaseModel):
    # Tek belge (geriye uyumlu) VEYA çapraz-belge (document_ids). En az biri gerekli.
    document_id: Optional[int] = None
    document_ids: Optional[List[int]] = None
    query: str
    model_name: str = config.LLM_MODEL
    ablation: Optional[str] = None    # "flat_rag" → saf RAG modu (ölçüm/benchmark için)
    history: Optional[List[Dict[str, str]]] = None   # önceki sohbet turları (soru yoğunlaştırma)
    return_context: bool = False      # True → meta'ya `context_blocks` eklenir (retrieval-recall ölçümü)

def check_ollama_status() -> bool:
    """
    Yerel LLM sağlayıcısına erişilebilir mi? Yalnız `ollama` sağlayıcısında hızlı `/api/tags`
    kontrolü yapılır; `openai_compat` (vLLM/LM Studio/llama.cpp) vb.'de kapı ATLANIR — aksi halde
    Ollama çalışmasa bile sağlıklı bir openai_compat kurulumu 503 alırdı (motor iddiasının ihlali).
    Çökme durumları zaten dayanıklılık merdiveni + extractive yedekle karşılanır.
    """
    if (config.LLM_PROVIDER or "ollama").lower() != "ollama":
        return True
    try:
        response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=config.OLLAMA_HEALTH_TIMEOUT)
        return response.status_code == 200
    except Exception:
        return False

def clean_json_response(text: str) -> str:
    """
    LLM yanıtından JSON'u sağlam biçimde çeker (zayıf modeller için): <think> ayıkla,
    kod bloğu varsa al, yoksa ilk '{' ile son '}' aralığını al, trailing virgülleri temizle.
    """
    text = strip_think(text)
    match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL | re.IGNORECASE)
    if match:
        text = match.group(1)
    else:
        s, e = text.find("{"), text.rfind("}")
        if s != -1 and e > s:
            text = text[s:e + 1]
    text = re.sub(r",\s*([}\]])", r"\1", text)   # sonda kalan virgül: {..,} → {..}
    return text

def calculate_approx_tokens(text: str) -> int:
    """Metnin yaklaşık token boyutunu hesaplar (Türkçe için kelime * oran)."""
    words = len(text.split())
    return int(words * config.TOKEN_PER_WORD)

def lexical_semantic_rerank(query: str, candidates: List[Dict[str, Any]], top_k: int = 3) -> List[Dict[str, Any]]:
    """Lexical-Semantik yeniden sıralayıcı (model-bağımsız BM25+n-gram; bkz. src/engine/rerank.py)."""
    return engine_rerank(query, candidates, top_k)

@app.get("/api/health")
def health_check():
    """Sistem sağlığı + LLM sağlayıcısı durumu. Sağlayıcı-duyarlı (ollama vs openai_compat)."""
    provider = (config.LLM_PROVIDER or "ollama").lower()
    ollama_ok = False
    models = []
    if provider == "ollama":
        try:
            response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=config.OLLAMA_HEALTH_TIMEOUT)
            if response.status_code == 200:
                ollama_ok = True
                models = [m["name"] for m in response.json().get("models", [])]
        except Exception:
            pass
    else:
        # openai_compat vb.: `/api/tags` yok. Sağlayıcı erişilebilir kabul edilir; ayrıntılı
        # teşhis `/api/health/probe` ile yapılır. Model listesi olarak yapılandırılmış model verilir.
        ollama_ok = True
        models = [config.LLM_MODEL]

    return {
        "status": "healthy",
        "llm_provider": provider,
        "ollama_connected": ollama_ok,   # geriye uyumlu anahtar (UI rozeti); provider!=ollama'da erişilebilirlik
        "available_models": models
    }

@app.get("/api/health/probe")
def health_probe():
    """
    Seçili LLM + embedder'a birer mini çağrı atıp gecikme + hata durumunu döner
    (kurulum/uyumluluk teşhisi). Model yükleme yavaş olabilir; bu uçtan bilinçli çağrılır.
    """
    import time as _t
    result = {"llm": {"model": config.LLM_MODEL, "provider": config.LLM_PROVIDER},
              "embedder": {"model": config.EMBED_MODEL, "provider": config.EMBED_PROVIDER}}
    t0 = _t.perf_counter()
    try:
        out = get_llm(config.LLM_MODEL).generate("Yalnızca 'OK' yaz.", temperature=0.0)
        result["llm"].update({"ok": True, "latency_s": round(_t.perf_counter() - t0, 2),
                              "sample": (out or "")[:40]})
    except Exception as e:
        result["llm"].update({"ok": False, "error": str(e)})
    t1 = _t.perf_counter()
    try:
        vec = db_manager.embedder.embed_query("test")
        result["embedder"].update({"ok": True, "latency_s": round(_t.perf_counter() - t1, 2),
                                   "dim": len(vec)})
    except Exception as e:
        result["embedder"].update({"ok": False, "error": str(e)})
    return result

@app.get("/api/documents/list")
def list_documents():
    """Yüklenen tüm dokümanları listeler."""
    try:
        return db_manager.get_documents()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/api/documents/{document_id}")
def delete_document(document_id: int):
    """Bir dokümanı sistemden siler."""
    try:
        db_manager.delete_document(document_id)
        return {"message": f"Doküman {document_id} başarıyla silindi."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/documents/{document_id}/toc")
def get_document_toc(document_id: int):
    """Belirli bir dokümanın TOC hiyerarşisini listeler."""
    try:
        nodes = db_manager.get_document_nodes(document_id)
        if not nodes:
            raise HTTPException(status_code=404, detail="Doküman veya TOC yapısı bulunamadı.")
        return nodes
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

ALLOWED_EXTENSIONS = (".pdf", ".md", ".txt")


def _sanitize_display_name(filename: str) -> str:
    """
    Path traversal savunması: dizin bileşenlerini (`../`, `C:\\...`, `/`) at, yalnız taban adı
    tut, tehlikeli karakterleri sadeleştir. Baştaki noktalar (gizli/uzantısız) temizlenir.
    Uzantı korunur (izin listesi upload endpoint'inde ayrıca doğrulanır).
    """
    base = os.path.basename(filename or "")
    base = base.replace("\\", "").replace("/", "")          # kalan ayraçlar
    base = re.sub(r"[^\w.\-]", "_", base, flags=re.UNICODE)   # güvenli küme (harf/rakam/._-)
    base = base.lstrip(".")                                   # ".htaccess" / ".." → gövde
    return base or "belge"


def _prune_upload_status(now: float = None, ttl: int = None):
    """Bitmiş (completed/failed) job'ları TTL sonrası bellekten düşürür (sınırsız birikimi önler)."""
    now = now if now is not None else time.time()
    ttl = ttl if ttl is not None else config.UPLOAD_STATUS_TTL_S
    for jid in [j for j, s in list(UPLOAD_STATUS.items())
                if s.get("_finished_at") and (now - s["_finished_at"]) > ttl]:
        UPLOAD_STATUS.pop(jid, None)


def _finish_status(job_id: str, status: dict):
    """Bitmiş job durumunu TTL damgasıyla yazar."""
    status["_finished_at"] = time.time()
    UPLOAD_STATUS[job_id] = status


def process_uploaded_document(job_id: str, display_name: str, stored_name: str,
                              temp_path: str, temp_dir: str):
    UPLOAD_STATUS[job_id] = {
        "status": "processing",
        "stage": "parsing_pdf",
        "current": 0,
        "total": 0,
        "percentage": 0.0,
        "message": "PDF dosyasının sayfa yapısı analiz ediliyor..."
    }

    try:
        file_ext = os.path.splitext(display_name)[1].lower()

        # Progress callback for parser
        def parser_callback(current, total):
            UPLOAD_STATUS[job_id] = {
                "status": "processing",
                "stage": "parsing_pdf",
                "current": current,
                "total": total,
                "percentage": round((current / total) * 100, 1),
                "message": f"PDF ayrıştırılıyor: Sayfa {current}/{total} (%{round((current / total) * 100, 1)})"
            }

        if file_ext == ".pdf":
            # PDF: gömülü TOC önceliği + sezgisel yol + finalize (depth fold + is_leaf)
            toc_nodes = TOCExtractor.extract_tree(temp_path, progress_callback=parser_callback)
        else:
            with open(temp_path, "r", encoding="utf-8", errors="ignore") as f:
                markdown_content = f.read()
            raw_nodes = TOCExtractor.extract_toc_tree(markdown_content)
            toc_nodes = TOCExtractor.finalize_tree(raw_nodes, config.MAX_TREE_DEPTH)

        UPLOAD_STATUS[job_id] = {
            "status": "processing",
            "stage": "extracting_toc",
            "current": 100,
            "total": 100,
            "percentage": 100.0,
            "message": "TOC hiyerarşik başlık ağacı çıkarıldı, indeksleniyor..."
        }
        
        # Progress callback for db manager (ChromaDB embedding)
        def db_callback(current, total):
            UPLOAD_STATUS[job_id] = {
                "status": "processing",
                "stage": "embedding",
                "current": current,
                "total": total,
                "percentage": round((current / total) * 100, 1),
                "message": f"ChromaDB veritabanı oluşturuluyor: {current}/{total} paragraf vektörleştirildi (%{round((current / total) * 100, 1)})"
            }
            
        document_id = db_manager.add_document(display_name, temp_path, toc_nodes, progress_callback=db_callback)

        # Kalıcı konuma taşı: disk adı uuid önekli (stored_name) → çakışma yok; DB satırı id ile
        # güncellenir (filename benzersiz olmayabilir).
        uploads_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "uploads"))
        os.makedirs(uploads_dir, exist_ok=True)
        permanent_path = os.path.join(uploads_dir, stored_name)
        if os.path.exists(temp_path):
            shutil.move(temp_path, permanent_path)
            cursor = db_manager.sqlite_conn.cursor()
            cursor.execute("UPDATE documents SET file_path = ? WHERE id = ?", (permanent_path, document_id))
            db_manager.sqlite_conn.commit()

        _finish_status(job_id, {
            "status": "completed",
            "document_id": document_id,
            "filename": display_name,
            "node_count": len(toc_nodes),
            "message": "Belge başarıyla yüklendi ve indekslendi."
        })
    except Exception as e:
        _finish_status(job_id, {
            "status": "failed",
            "message": f"Dosya işleme hatası: {str(e)}"
        })
    finally:
        try:
            shutil.rmtree(temp_dir)
        except Exception:
            pass

@app.post("/api/documents/upload")
async def upload_document(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    """PDF/MD/TXT belge yükler (sanitize + boyut sınırı), arka planda parse+indeksler."""
    _prune_upload_status()
    display_name = _sanitize_display_name(file.filename)   # path-traversal savunması
    file_ext = os.path.splitext(display_name)[1].lower()

    if file_ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Sadece PDF, Markdown (.md) veya Metin (.txt) dosyaları desteklenmektedir.")

    # Async oku (event loop bloklanmasın) + boyut sınırı.
    content = await file.read()
    if len(content) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"Dosya çok büyük (sınır: {config.MAX_UPLOAD_MB} MB).")

    stored_name = f"{uuid.uuid4().hex[:8]}_{display_name}"   # disk adı: çakışma önleme
    temp_dir = tempfile.mkdtemp()
    temp_path = os.path.join(temp_dir, stored_name)
    try:
        with open(temp_path, "wb") as buffer:
            buffer.write(content)
    except Exception as e:
        try:
            shutil.rmtree(temp_dir)
        except Exception:
            pass
        raise HTTPException(status_code=500, detail=f"Dosya kaydetme hatası: {str(e)}")

    job_id = str(uuid.uuid4())
    background_tasks.add_task(process_uploaded_document, job_id, display_name, stored_name, temp_path, temp_dir)

    return {"job_id": job_id}

@app.get("/api/documents/upload/progress/{job_id}")
def get_upload_progress(job_id: str):
    _prune_upload_status()
    if job_id not in UPLOAD_STATUS:
        raise HTTPException(status_code=404, detail="İşlem bulunamadı.")
    # TTL damgası dahili alan; istemciye sızdırma.
    return {k: v for k, v in UPLOAD_STATUS[job_id].items() if k != "_finished_at"}

# ==========================================================================
# Faz 3: Recursive Descent Navigasyonu + Yaprak-içi Scoped Retrieval
# ==========================================================================

def _descent_prompt(query: str, frontier: List[Dict[str, Any]], heatmap: Dict[Any, float]) -> str:
    # Dil-adaptif (Faz 6.1): etiketler + yönerge sorgu diline göre (config.LANG=auto→algıla).
    lang = prompts.resolve_lang(query)
    lab = prompts.LABELS[lang]
    # Adaptif: geniş seviyede (zayıf modeli boğmamak için) özetleri kısalt.
    summ_len = 100 if len(frontier) > 15 else 200
    lines = []
    for n in frontier:
        nid = n["id"]
        score = heatmap.get(nid, heatmap.get(str(nid)))
        heat = f" [{lab['match']} %{score * 100:.0f}]" if score else ""
        kind = lab["has_children"] if not n.get("is_leaf") else lab["leaf"]
        summary = (n.get("summary") or "").strip().replace("\n", " ")[:summ_len]
        lines.append(f"[ID:{nid}] {n['heading']} ({kind}){heat}\n    {lab['summary']}: {summary}")
    tree_text = "\n".join(lines)
    return prompts.descent(query, tree_text, lang)


def _ask_descent(model_name: str, query: str, frontier: List[Dict[str, Any]], heatmap: Dict[Any, float]):
    """Descent JSON'unu ister; parse başarısızsa 1 kez onarım (json_mode + katı yönerge) dener."""
    llm = get_llm(model_name)
    base_prompt = _descent_prompt(query, frontier, heatmap)
    for attempt in range(2):
        prompt = base_prompt if attempt == 0 else (
            base_prompt + "\n\nUYARI: Yanıtın SADECE geçerli JSON olmalı; açıklama/markdown/metin ekleme.")
        try:
            raw = llm.generate(prompt, temperature=0.0, json_mode=(attempt == 1))
            data = json.loads(clean_json_response(raw))
            if isinstance(data, dict):
                return data
        except Exception:
            continue
    return None


def _cap_frontier(frontier: List[Dict[str, Any]], heatmap: Dict[Any, float], cap: int = 25):
    """Çok geniş seviyelerde (örn. yüzlerce L1) frontier'ı ısı haritasına göre buda."""
    if len(frontier) <= cap:
        return frontier
    def sc(n):
        return heatmap.get(n["id"], heatmap.get(str(n["id"]), 0)) or 0
    return sorted(frontier, key=sc, reverse=True)[:cap]


def _valid_ids(raw_list, present_ids):
    out = []
    for i in raw_list or []:
        if isinstance(i, (int, str)) and str(i).isdigit() and int(i) in present_ids:
            out.append(int(i))
    return out


def _aggregate_heatmap(heatmap, children_map):
    """
    Her düğüme alt-ağacındaki EN YÜKSEK ısı skorunu yayar (ancestor aggregation).
    İç düğüm başlıklarının içeriği/özeti çoğu zaman bilgisizdir; bu yayılım sayesinde
    descent kök seviyede "ilgili içerik bu dalın altında" sinyalini görebilir
    (örn. "LVEF" kök başlıklarda geçmese de Proje 1 alt-ağacında eşleştiği için parlar).
    """
    agg = {}

    def visit(nid):
        if nid in agg:
            return agg[nid]
        best = heatmap.get(nid, heatmap.get(str(nid), 0)) or 0
        agg[nid] = best  # döngü koruması (ağaçta yok ama güvenli)
        for ch in children_map.get(nid, []):
            best = max(best, visit(ch["id"]))
        agg[nid] = best
        return best

    for root in children_map.get(None, []):
        visit(root["id"])
    return agg


def run_recursive_descent(document_id, query, children_map, node_map, heatmap, model_name, trace):
    """
    Ağaçta seviye seviye inerek soruyla ilgili hedef düğümleri toplar.
    Döner: (targets, confidence, descended). descended = inilen iç (bölüm başlığı)
    düğümleri; listeleme/genel-bakış sorularında bunların özetleri de kullanılır.
    """
    targets = set()
    descended = set()
    visited = set()
    frontier = list(children_map.get(None, []))
    calls = 0
    confidence = "MEDIUM"

    while frontier and calls < config.MAX_DESCENT_CALLS:
        present = _cap_frontier(frontier, heatmap)
        data = _ask_descent(model_name, query, present, heatmap)
        calls += 1
        if data is None:
            confidence = "LOW"
            break

        confidence = data.get("confidence", "MEDIUM")
        present_ids = {n["id"] for n in present}
        select_ids = _valid_ids(data.get("select"), present_ids)
        descend_ids = _valid_ids(data.get("descend"), present_ids)

        targets.update(select_ids)

        next_frontier = []
        for nid in descend_ids:
            kids = children_map.get(nid, [])
            if kids:
                next_frontier.extend(kids)
                descended.add(nid)  # inilen bölüm başlığı (özeti listelemede kullanılır)
            else:
                targets.add(nid)  # yaprak: daha derine inilemez, hedef say

        if select_ids or descend_ids:
            trace.append(f"🧭 **Descent (tur {calls}):** okunacak={select_ids or '-'} · inilen={descend_ids or '-'}")

        if not descend_ids:
            break
        visited.update(present_ids)
        frontier = [n for n in next_frontier if n["id"] not in visited]

    return targets, confidence, descended


_ABSTRACT_HEADINGS = {"özet", "abstract", "ozet", "öz", "summary"}


def _abstract_node_ids(nodes):
    """
    ÖZET/ABSTRACT düğümlerinin id'leri. Bunlar belgenin en bilgi-yoğun bölümleridir;
    factual sorularda kesin bilgi (veri kaynakları, sınırlılıklar vb.) genelde buradadır.
    Her sorgunun kapsamına eklenir — rerank alakasızsa zaten elemekte, riski düşük.
    """
    return {n["id"] for n in nodes if (n.get("heading") or "").strip().lower() in _ABSTRACT_HEADINGS}


def _should_run_descent(nodes):
    """
    Recursive descent ancak yeterince zengin/derin ağaçta değer katar. Düz/küçük ağaçta
    (örn. bölüm-yaprağı tezler) descent çoğunlukla LOW→fallback verdiğinden, ısı-kapsamlı
    arama zaten yeterli olur ve descent'in LLM çağrısı boşa gider. Eşik altı → atla.
    """
    return len(nodes) >= config.DESCENT_MIN_NODES


def _synthesis_prompt(query: str, final_context: str) -> str:
    # Dil-adaptif (Faz 6.1): yanıt dili sorgu diline göre (İngilizce belge → İngilizce cevap).
    return prompts.synthesis(query, final_context, prompts.resolve_lang(query))


def _extractive_answer(context_blocks: List[str]) -> str:
    """LLM tamamen çökerse bile kullanıcı eli boş dönmesin — en iyi pasajlar."""
    # Dil: sorgu yok; en iyi pasajların dilinden algıla (İngilizce belgede İngilizce başlık).
    lang = prompts.resolve_lang(" ".join(context_blocks[:3])) if context_blocks else "tr"
    if context_blocks:
        return prompts.EXTRACTIVE_HEADER[lang] + "\n\n" + "\n\n".join(context_blocks[:3])
    return prompts.EXTRACTIVE_EMPTY[lang]


# ==========================================================================
# Faz 6.6: Ablation ZİNCİRİ — her kademe bir mekanizma ekler (izole katkı ölçümü)
#   flat_rag  : saf RAG (ağaç/descent kapalı, global vektör top-k)
#   tree_only : + ağaç/descent (SALT yapısal routing; ısı ipucu ve ısı-kapsamı YOK)
#   dual      : + çift-hat (descent'e ısı ipucu + kapsam = yapısal ∪ ısı-zirvesi)
#   heat_prop : + ısı-ata-yayılımı (descent yayılmış ısıyla çalışır)
#   none      : tam sistem (+ ÖZET/ABSTRACT'ı her sorgunun kapsamına kat)
# ==========================================================================
ABLATION_CHAIN = ["flat_rag", "tree_only", "dual", "heat_prop", "none"]


def _ablation_flags(mode: str = None) -> Dict[str, bool]:
    """Bir ablation kademesinde hangi mekanizmaların AÇIK olduğunu döndürür."""
    mode = mode or "none"
    return {
        "heat_hints": mode in ("dual", "heat_prop", "none"),   # descent'e ısı ipucu ver
        "dual_scope": mode in ("dual", "heat_prop", "none"),   # kapsam = yapısal ∪ ısı-zirvesi
        "heat_prop": mode in ("heat_prop", "none"),            # ısıyı atalara yay
        "abstract": mode == "none",                            # ÖZET/ABSTRACT'ı kapsama kat
    }


def _densify_heatmap(scored_hits: List[Dict[str, Any]]) -> Dict[Any, float]:
    """
    Düğüm ısı skoru = en iyi chunk skoru × (1 + 0.1·log2(eşleşen chunk sayısı)).
    Yoğun eşleşen bölüm, tek şanslı eşleşmeden ayrışır (bkz. FAZ 5.3).
    """
    node_chunk_scores: Dict[Any, List[float]] = {}
    for hit in scored_hits:
        n_id = hit["metadata"].get("node_id")
        node_chunk_scores.setdefault(n_id, []).append(hit["hybrid_score"])
    return {
        n_id: round(max(scs) * (1 + 0.1 * math.log2(len(scs))), 4)
        for n_id, scs in node_chunk_scores.items()
    }


def _passage_block(res: Dict[str, Any], label: str = "Pasaj") -> str:
    """Bir arama sonucunu alıntılı bağlam bloğuna çevirir (bölüm yolu + varsa sayfa)."""
    meta = res["metadata"]
    page = meta.get("start_page")
    page_str = f", s.{page}" if page and page != -1 else ""
    return f"--- {label} ({meta.get('path', 'Genel')}{page_str}) ---\n{res['content']}"


def _flat_rag_context(query, reranked_hits, heatmap_scores, trace):
    """
    ABLATION="flat_rag": ağaç/descent kapalı, saf RAG — global vektör top-k pasajları → sentez.
    Aegis vs saf RAG karşılaştırması için (paper). Aynı (qa_prompt, meta, extractive) döner.
    """
    blocks, tokens, budget = [], 0, config.TOKEN_BUDGET
    for idx, res in enumerate(reranked_hits[:config.CONTEXT_PASSAGES]):
        block = _passage_block(res, f"Pasaj #{idx + 1}")
        t = calculate_approx_tokens(block)
        if tokens + t > budget:
            break
        blocks.append(block)
        tokens += t
    trace.append(f"🧪 **ABLATION (flat_rag):** ağaç/descent kapalı; {len(blocks)} global pasaj → sentez.")
    meta = {
        "selected_node_ids": [], "execution_policy": "Flat RAG (ablation)",
        "fallback_triggered": True, "context_tokens": tokens,
        "descent_ran": False,
        "_context_blocks": list(blocks),
        "heatmap_scores": heatmap_scores, "trace": trace,
    }
    return _synthesis_prompt(query, "\n\n".join(blocks)), meta, _extractive_answer(blocks)


def _subtree_ids(root_ids, children_map):
    """Verilen düğümler + tüm alt-ağaç (descendant) node_id kümesi (scoped arama kapsamı)."""
    out = set()
    stack = list(root_ids)
    while stack:
        nid = stack.pop()
        if nid in out:
            continue
        out.add(nid)
        for ch in children_map.get(nid, []):
            stack.append(ch["id"])
    return out


def _gather_doc_context(document_id: int, query: str, model_name: str,
                        query_embedding: List[float], budget: int, trace: List[str],
                        source_label: str = "", ablation: str = None) -> Dict[str, Any]:
    """
    TEK belge için çekirdek retrieval: global çift-hat ısı haritası → recursive descent →
    çift-hat kapsam kesişimi → kapsam-içi scoped pasaj + özet toplama. Hem tek-belge
    (`_build_query_context`) hem çok-belge (`_build_multi_doc_context`) yolu bunu paylaşır;
    böylece orkestrasyon mantığı tek yerde kalır (drift yok).

    `source_label` boşken (tek-belge) çıktı/trace mevcut davranışla birebir aynıdır.
    Doluysa (çok-belge) pasaj/özet blokları ve trace o belgeyle etiketlenir (alıntı atfı).
    `ablation` (Faz 6.6) mekanizmaları kademe kademe kapatır; None/"none" = tam sistem.
    Döner: dict(has_nodes, blocks, tokens, structural_roots, heatmap_top, heatmap_scores, descent_ok, descent_ran).
    """
    slabel = f"{source_label} · " if source_label else ""   # blok içi etiket öneki
    tp = f"{source_label} " if source_label else ""          # trace satırı öneki
    flags = _ablation_flags(ablation)
    empty = {"has_nodes": False, "blocks": [], "tokens": 0, "structural_roots": set(),
             "heatmap_top": [], "heatmap_scores": {}, "descent_ok": False, "descent_ran": False}

    nodes = db_manager.get_document_nodes(document_id)
    if not nodes:
        return empty
    node_map = {n["id"]: n for n in nodes}
    children_map: Dict[Any, List[Dict[str, Any]]] = {}
    for n in nodes:
        children_map.setdefault(n["parent_id"], []).append(n)

    # 1. Heatmap (global çift-hat: ChromaDB + rerank) — UI + descent ipucu.
    #    Sorgu embedding'i bir kez hesaplanıp paylaşılır; ısı daha çok chunk'tan yoğunlaştırılır.
    semantic_raw = db_manager.query_chroma(document_id, query, top_k=config.SCOPED_TOP_K,
                                           query_embedding=query_embedding)
    scored_hits = lexical_semantic_rerank(query, semantic_raw, top_k=config.SCOPED_TOP_K)
    reranked_hits = scored_hits[:config.RERANK_TOP_K]   # global fallback bağlamı için ilk-k
    heatmap_scores = _densify_heatmap(scored_hits)
    trace.append(f"🔥 **{tp}Semantik Isı Haritası:** {len(heatmap_scores)} düğüm pozitif eşleşme aldı.")

    # 2. Recursive Descent (yeterince zengin ağaçta; düz/küçük ağaçta boşa LLM çağrısını atla).
    descent_ran = _should_run_descent(nodes)   # benchmark kapsama kolonu için (Faz 6.6 düzeltme)
    if descent_ran:
        # Ablation kademesi: ısı ipucu hiç yok (tree_only) / ham ısı (dual) / atalara yayılmış (tam).
        if flags["heat_prop"]:
            descent_heatmap = _aggregate_heatmap(heatmap_scores, children_map)  # ısıyı atalara yay
        elif flags["heat_hints"]:
            descent_heatmap = heatmap_scores
        else:
            descent_heatmap = {}      # tree_only: salt yapısal routing
        targets, confidence, descended = run_recursive_descent(
            document_id, query, children_map, node_map, descent_heatmap, model_name, trace
        )
        descent_ok = bool(targets) and confidence != "LOW"
        if descent_ok:
            trace.append(f"🎯 **{tp}Descent tamamlandı:** hedef düğümler {sorted(targets)} (güven: {confidence}).")
        else:
            trace.append(f"⚠️ **{tp}Descent zayıf/sonuçsuz → ısı haritası kapsamına geçiliyor.**")
    else:
        targets, descended, descent_ok = set(), set(), False
        trace.append(f"⏭️ **{tp}Düz/küçük ağaç ({len(nodes)} düğüm):** descent atlandı → doğrudan ısı-kapsamlı arama (hız).")

    # 3. Bağlam: özetler + kapsam-içi pasajlar (Context Economy).
    #    ÇİFT-HAT KESİŞİMİ: kapsam = yapısal hedefler (descent) ∪ ısı-haritası zirvesi ∪ ÖZET/ABSTRACT.
    context_blocks: List[str] = []
    tokens = 0
    heatmap_top = [nid for nid, _ in sorted(heatmap_scores.items(), key=lambda kv: kv[1], reverse=True)[:3]]
    abstract_ids = _abstract_node_ids(nodes)
    structural_roots = set(targets) | set(descended)
    # Ablation: çift-hat kapsam birleşimi ve ÖZET/ABSTRACT enjeksiyonu kademeye göre açılır.
    scope_heat = set(heatmap_top) if flags["dual_scope"] else set()
    scope_abstract = abstract_ids if flags["abstract"] else set()
    scope_roots = structural_roots | scope_heat | scope_abstract

    if scope_roots:
        # 3a. Özetler: önce yapısal hedefler (en sığ = bölüm başlıkları), sonra ısı-zirvesi.
        summary_budget = int(budget * 0.5)
        summary_ids = sorted(structural_roots, key=lambda i: (node_map[i]["level"] if i in node_map else 99, i))
        summary_ids += [n for n in scope_heat if n not in structural_roots]
        for tid in summary_ids:
            node = node_map.get(tid)
            summ = (node.get("summary") or "").strip() if node else ""
            if summ:
                block = f"[ÖZET — {slabel}{node['path']}]: {summ}"
                t = calculate_approx_tokens(block)
                if tokens + t <= summary_budget:
                    context_blocks.append(block)
                    tokens += t

        # 3b. Kapsam-içi scoped pasaj araması (yapısal + ısı-zirvesi alt-ağaçları İÇİNDE)
        scope = list(_subtree_ids(scope_roots, children_map))
        scoped = db_manager.query_chroma(document_id, query, top_k=config.SCOPED_TOP_K,
                                         node_ids=scope, query_embedding=query_embedding)
        scoped = lexical_semantic_rerank(query, scoped, top_k=config.CONTEXT_PASSAGES)
        for res in scoped:
            block = _passage_block(res, f"{slabel}Pasaj")
            t = calculate_approx_tokens(block)
            if tokens + t <= budget:
                context_blocks.append(block)
                tokens += t
            else:
                break
        trace.append(f"🔎 **{tp}Kapsam-içi arama:** {len(scope)} düğüm (yapısal {sorted(structural_roots) or '-'} + ısı {sorted(scope_heat) or '-'} + özet {sorted(scope_abstract) or '-'}) → {len(scoped)} pasaj bağlama alındı.")

    # 3c. Tam global fallback: ne yapısal hedef ne ısı sinyali varsa
    if not context_blocks:
        trace.append(f"🔍 **{tp}Global ChromaDB okuması (kapsam yok)...**")
        for idx, res in enumerate(reranked_hits):
            block = _passage_block(res, f"{slabel}Semantik Parça #{idx + 1}")
            t = calculate_approx_tokens(block)
            if tokens + t <= budget:
                context_blocks.append(block)
                tokens += t
            else:
                break

    return {"has_nodes": True, "blocks": context_blocks, "tokens": tokens,
            "structural_roots": structural_roots, "heatmap_top": heatmap_top,
            "heatmap_scores": heatmap_scores, "descent_ok": descent_ok,
            "descent_ran": descent_ran}


def _build_query_context(document_id: int, query: str, model_name: str, ablation: str = None):
    """
    TEK belge: çekirdek retrieval (`_gather_doc_context`) + alıntılı sentez prompt'u kurar.
    Döner: (qa_prompt, meta, extractive). `ablation` = Faz 6.6 zinciri (`ABLATION_CHAIN`):
    flat_rag (saf RAG) → tree_only → dual → heat_prop → none (tam sistem).
    """
    ablation = ablation or config.ABLATION
    trace: List[str] = []
    query_embedding = db_manager.embedder.embed_query(query)

    # ABLATION: saf RAG (ağaç/descent kapalı) — global pasajlarla doğrudan sentez.
    if ablation == "flat_rag":
        semantic_raw = db_manager.query_chroma(document_id, query, top_k=config.SCOPED_TOP_K,
                                               query_embedding=query_embedding)
        scored_hits = lexical_semantic_rerank(query, semantic_raw, top_k=config.SCOPED_TOP_K)
        heatmap_scores = _densify_heatmap(scored_hits)
        trace.append(f"🔥 **Semantik Isı Haritası:** {len(heatmap_scores)} düğüm pozitif eşleşme aldı.")
        return _flat_rag_context(query, scored_hits, heatmap_scores, trace)

    doc = _gather_doc_context(document_id, query, model_name, query_embedding,
                              config.TOKEN_BUDGET, trace, ablation=ablation)
    if not doc["has_nodes"]:
        raise HTTPException(status_code=404, detail="Dokümana ait TOC ağacı bulunamadı.")

    trace.append(f"📊 **Context Economy:** {doc['tokens']} / {config.TOKEN_BUDGET} yaklaşık token.")
    qa_prompt = _synthesis_prompt(query, "\n\n".join(doc["blocks"]))
    structural_roots = doc["structural_roots"]
    # UI vurgusu: yapısal hedefler varsa onları, yoksa ısı-zirvesini göster.
    selected = sorted(structural_roots) if structural_roots else sorted(doc["heatmap_top"])
    policy = "Recursive Descent" if doc["descent_ok"] else "Isı-Kapsamlı Fallback"
    if ablation and ablation != "none":
        policy += f" [ablation: {ablation}]"     # hangi zincir kademesi koşuldu (Faz 6.6)
    meta = {
        "selected_node_ids": selected,
        "execution_policy": policy,
        "ablation": ablation or "none",
        "fallback_triggered": not doc["descent_ok"],
        "descent_ran": doc["descent_ran"],
        "context_tokens": doc["tokens"],
        "heatmap_scores": doc["heatmap_scores"],
        "_context_blocks": list(doc["blocks"]),
        "trace": trace,
    }
    return qa_prompt, meta, _extractive_answer(doc["blocks"])


# ==========================================================================
# Faz 5.5: Soru yoğunlaştırma (sohbet) + Çapraz-belge routing
# ==========================================================================

def _resolve_document_ids(payload: "QueryRequest") -> List[int]:
    """document_ids öncelikli (sıra korunarak tekilleştirilir); yoksa document_id; ikisi de yoksa 400."""
    if payload.document_ids:
        return list(dict.fromkeys(payload.document_ids))
    if payload.document_id is not None:
        return [payload.document_id]
    raise HTTPException(status_code=400, detail="document_id veya document_ids gerekli.")


def _condense_prompt(query: str, history: List[Dict[str, str]]) -> str:
    convo = "\n".join(f"{h.get('role', '?')}: {h.get('content', '')}" for h in history[-6:])
    # Dil: takip sorusu + geçmişten algıla (config.LANG=auto).
    return prompts.condense(query, convo, prompts.resolve_lang(query, convo))


def _condense_question(model_name: str, query: str, history: Optional[List[Dict[str, str]]]) -> str:
    """
    Takip sorusunu (history varsa) tek ucuz LLM çağrısıyla bağımsız soruya çevirir.
    Yedek: history yoksa veya çağrı patlarsa/boş dönerse ham soru (dayanıklılık).
    """
    if not history:
        return query
    try:
        raw = get_llm(model_name).generate(_condense_prompt(query, history), temperature=0.0)
        out = strip_think(raw or "").strip().strip('"')
        return out or query
    except Exception:
        return query


def _doc_summary(document_id: int) -> str:
    """Belgenin kısa tanıtımı (kök düğüm özetleri) — belge seçimi frontier'ı için."""
    roots = db_manager.get_children(document_id, None)
    parts = [((r.get("summary") or r.get("heading") or "").strip()) for r in roots[:5]]
    return " · ".join(p for p in parts if p)[:400]


def _doc_selection_prompt(query: str, docs: List[Dict[str, Any]]) -> str:
    lang = prompts.resolve_lang(query)
    lab = prompts.LABELS[lang]["summary"]
    docs_text = chr(10).join(f"[ID:{d['id']}] {d['filename']}\n    {lab}: {d['summary']}" for d in docs)
    return prompts.doc_selection(query, docs_text, lang)


def _select_documents(model_name: str, query: str, docs: List[Dict[str, Any]]) -> List[int]:
    """Çapraz-belge sıfırıncı seviye: ilgili belge(ler)i seçer. Yedek: tüm belgeler."""
    all_ids = [d["id"] for d in docs]
    if len(docs) <= 1:
        return all_ids
    try:
        raw = get_llm(model_name).generate(_doc_selection_prompt(query, docs), temperature=0.0)
        data = json.loads(clean_json_response(raw))
        chosen = _valid_ids(data.get("documents"), set(all_ids))
        return chosen or all_ids
    except Exception:
        return all_ids


def _build_multi_doc_context(document_ids: List[int], query: str, model_name: str):
    """
    ÇAPRAZ-BELGE: (1) belge seçimi (sıfırıncı seviye), (2) seçilen her belge için çekirdek
    retrieval'ı (`_gather_doc_context`) bölünmüş bütçeyle koş, (3) blokları birleştir → tek sentez.
    Alıntılar belge adıyla etiketlenir (karşılaştırma sorularında atıf netliği).
    """
    trace: List[str] = []
    docs_meta = {d["id"]: d["filename"] for d in db_manager.get_documents()}
    docs = []
    for did in document_ids:
        if db_manager.get_document_nodes(did):
            docs.append({"id": did, "filename": docs_meta.get(did, f"Belge {did}"),
                         "summary": _doc_summary(did)})
    if not docs:
        raise HTTPException(status_code=404, detail="Seçili belgelerde TOC ağacı bulunamadı.")

    selected = _select_documents(model_name, query, docs)
    sel_names = [d["filename"] for d in docs if d["id"] in selected]
    trace.append(f"📚 **Belge seçimi:** {len(docs)} belgeden {len(selected)} seçildi → {sel_names}.")

    query_embedding = db_manager.embedder.embed_query(query)
    per_doc_budget = max(400, config.TOKEN_BUDGET // max(1, len(selected)))
    all_blocks: List[str] = []
    total_tokens = 0
    any_descent = False
    any_ran = False
    for did in selected:
        label = docs_meta.get(did, f"Belge {did}")
        doc = _gather_doc_context(did, query, model_name, query_embedding,
                                  per_doc_budget, trace, source_label=label)
        all_blocks.extend(doc["blocks"])
        total_tokens += doc["tokens"]
        any_descent = any_descent or doc["descent_ok"]
        any_ran = any_ran or doc["descent_ran"]

    trace.append(f"📊 **Context Economy (çapraz-belge):** {total_tokens} / {config.TOKEN_BUDGET} yaklaşık token.")
    qa_prompt = _synthesis_prompt(query, "\n\n".join(all_blocks))
    meta = {
        # Çok-belge: node_id'ler belgeler arası çakıştığından UI ısı/seçim vurgusu bilinçli boş.
        "selected_node_ids": [],
        "execution_policy": f"Çapraz-Belge ({len(selected)} belge)",
        "fallback_triggered": not any_descent,
        "descent_ran": any_ran,
        "context_tokens": total_tokens,
        "heatmap_scores": {},
        "_context_blocks": list(all_blocks),
        "trace": trace,
    }
    return qa_prompt, meta, _extractive_answer(all_blocks)


def _prepare_context(payload: QueryRequest):
    """Ortak: soru yoğunlaştırma (history) + tek/çok belge yönlendirme. (qa_prompt, meta, extractive)."""
    doc_ids = _resolve_document_ids(payload)
    effective_query = _condense_question(payload.model_name, payload.query, payload.history)
    if len(doc_ids) == 1:
        result = _build_query_context(doc_ids[0], effective_query, payload.model_name, payload.ablation)
    else:
        result = _build_multi_doc_context(doc_ids, effective_query, payload.model_name)
    # Dahili bağlam blokları: yalnız açıkça istenirse (benchmark retrieval-recall) yanıta girer.
    blocks = result[1].pop("_context_blocks", [])
    if payload.return_context:
        result[1]["context_blocks"] = blocks
    if effective_query != payload.query:
        result[1]["trace"].insert(0, f"📝 **Soru yoğunlaştırıldı:** '{effective_query}'")
    return result


@app.post("/api/query")
def query_aegis(payload: QueryRequest):
    """Tam yanıt (JSON): boru hattı + tek seferde sentez."""
    if not check_ollama_status():
        raise HTTPException(status_code=503, detail="Yerel Ollama servisine bağlanılamadı.")
    qa_prompt, meta, extractive = _prepare_context(payload)
    try:
        # Sıcaklık 0.0 (config): benchmark tekrar-üretilebilirliği + alıntı sadakati.
        candidate = get_llm(payload.model_name).generate(
            qa_prompt, temperature=config.SYNTHESIS_TEMPERATURE).strip()
        answer = candidate if candidate else extractive   # boş yanıt → extractive yedek
    except Exception as e:
        # Sentez çökse bile kullanıcı eli boş dönmesin (zayıf-model dayanıklılığı).
        meta["trace"].append(f"⚠️ **Sentez hatası → extractive yedeğe geçildi:** {str(e)}")
        answer = extractive
    return {"answer": answer, **meta}


@app.post("/api/query/stream")
def query_aegis_stream(payload: QueryRequest):
    """
    Aynı boru hattı; sentez token-token akıtılır (algılanan hız ↑).
    Gövde: İLK satır = JSON meta (trace/heatmap/selected...), sonrası = cevap metni.
    """
    if not check_ollama_status():
        raise HTTPException(status_code=503, detail="Yerel Ollama servisine bağlanılamadı.")
    qa_prompt, meta, extractive = _prepare_context(payload)

    llm = get_llm(payload.model_name)

    def generate():
        yield json.dumps(meta, ensure_ascii=False) + "\n"
        produced = False
        try:
            for piece in llm.generate_stream(qa_prompt, temperature=config.SYNTHESIS_TEMPERATURE):
                produced = True
                yield piece
        except Exception:
            if not produced:            # hiç token gelmeden çöktüyse extractive yedek
                yield extractive

    return StreamingResponse(generate(), media_type="text/plain; charset=utf-8")
