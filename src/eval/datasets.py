"""
Standart benchmark yükleyicileri (Faz 6.2): FinanceBench + QASPER → Aegis golden_set şeması.

Akış: ham dataset → normalize edilmiş kayıtlar (`Record`) → belgeler indekslenip `doc_key→document_id`
eşlemesi kurulur → `to_golden_set` golden_set girdileri üretir (query + document_id + expect_any).

Yükleyiciler ve dönüştürücü SAF fonksiyonlardır (ağ/DB gerektirmez) → fixture ile testlenir.
Gerçek indeksleme (backend/DBManager) orkestratör script'in (tools/build_golden_from_dataset.py) işi.

- FinanceBench (PatronusAI/financebench): satır başına question/answer/doc_name/evidence.
- QASPER (allenai/qasper): paper_id → {title, abstract, full_text[section→paragraphs], qas[...]}.
  Cevap türü extractive_spans | free_form_answer | yes_no | unanswerable olabilir.
"""
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional


@dataclass
class Record:
    dataset: str
    doc_key: str                       # dataset-içi belge kimliği (doc_name / paper_id)
    question: str
    gold_answers: List[str] = field(default_factory=list)
    unanswerable: bool = False
    evidence: List[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
#  FinanceBench
# --------------------------------------------------------------------------- #
def load_financebench(rows: List[dict]) -> List[Record]:
    """financebench_open_source.jsonl satır listesi → Record listesi."""
    out = []
    for r in rows:
        q = (r.get("question") or "").strip()
        ans = (r.get("answer") or "").strip()
        if not q or not ans:
            continue
        ev = [e.get("evidence_text", "") for e in (r.get("evidence") or []) if isinstance(e, dict)]
        out.append(Record(
            dataset="financebench",
            doc_key=r.get("doc_name") or r.get("financebench_id") or "",
            question=q,
            gold_answers=[ans],
            evidence=[e for e in ev if e],
        ))
    return out


# --------------------------------------------------------------------------- #
#  QASPER
# --------------------------------------------------------------------------- #
def _qasper_gold(answer_obj: dict) -> Optional[dict]:
    """Bir QASPER answer bloğundan (altın_cevaplar, unanswerable, evidence) çıkarır."""
    a = answer_obj.get("answer", answer_obj)   # bazı dökümlerde düz, bazılarında sarmalı
    if a.get("unanswerable"):
        return {"golds": [], "unanswerable": True, "evidence": a.get("evidence", []) or []}
    golds = []
    if a.get("free_form_answer"):
        golds.append(a["free_form_answer"].strip())
    for span in (a.get("extractive_spans") or []):
        if span and span.strip():
            golds.append(span.strip())
    if a.get("yes_no") is not None:
        golds.append("Yes" if a["yes_no"] else "No")
    if not golds:
        return None
    return {"golds": golds, "unanswerable": False, "evidence": a.get("evidence", []) or []}


def load_qasper(data: Dict[str, dict]) -> List[Record]:
    """QASPER JSON (paper_id→paper) → Record listesi (her paper'ın her sorusu için)."""
    out = []
    for paper_id, paper in data.items():
        for qa in (paper.get("qas") or []):
            q = (qa.get("question") or "").strip()
            if not q:
                continue
            golds, unanswerable, evidence = [], False, []
            for ans in (qa.get("answers") or []):
                g = _qasper_gold(ans)
                if not g:
                    continue
                golds.extend(g["golds"])
                unanswerable = unanswerable or g["unanswerable"]
                evidence.extend(g["evidence"])
            # tekilleştir (sırayı koru)
            golds = list(dict.fromkeys(golds))
            out.append(Record(
                dataset="qasper",
                doc_key=paper_id,
                question=q,
                gold_answers=golds,
                unanswerable=unanswerable and not golds,
                evidence=[e for e in dict.fromkeys(evidence) if e],
            ))
    return out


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


# --------------------------------------------------------------------------- #
#  Golden-set dönüştürücü
# --------------------------------------------------------------------------- #
def to_golden_set(records: List[Record], doc_id_map: Dict[str, int],
                  include_unanswerable: bool = False) -> List[dict]:
    """
    Record'lardan Aegis golden_set girdileri üretir. `doc_id_map`: doc_key → indekslenmiş document_id
    (indekslenmemiş belgeler atlanır). Cevaplanamaz sorular varsayılan atlanır (expect'i yok).
    """
    out = []
    for r in records:
        if r.doc_key not in doc_id_map:
            continue
        if r.unanswerable and not include_unanswerable:
            continue
        entry = {
            "dataset": r.dataset,
            "document_id": doc_id_map[r.doc_key],
            "query": r.question,
            "expect_any": list(r.gold_answers),
        }
        if r.evidence:
            # Evaluation sidecar only. QASPER unions annotations, not one required set.
            entry["evidence_labels"] = {"doc_key": r.doc_key, "spans": list(r.evidence)}
        if r.unanswerable:
            entry["unanswerable"] = True
            entry["expect_any"] = []
        out.append(entry)
    return out


def index_records(records: List[Record], doc_source: Callable[[str], Optional[dict]],
                  indexer: Callable[[str, str, str], int]) -> Dict[str, int]:
    """
    Benzersiz belgeleri indeksleyip doc_key→document_id eşlemesi kurar (orkestratör kullanır).
    `doc_source(doc_key)` → indeksleme girdisi ({"path":..} ya da {"markdown":..}); None ise atla.
    `indexer(doc_key, kind, payload)` → document_id (backend/DBManager burada bağlanır).
    Saf iskele; gerçek I/O çağıran taraftan enjekte edilir (bu yüzden testlenebilir).
    """
    doc_id_map: Dict[str, int] = {}
    for key in dict.fromkeys(r.doc_key for r in records):
        if key in doc_id_map:
            continue
        src = doc_source(key)
        if not src:
            continue
        if "path" in src:
            doc_id_map[key] = indexer(key, "path", src["path"])
        elif "markdown" in src:
            doc_id_map[key] = indexer(key, "markdown", src["markdown"])
    return doc_id_map
