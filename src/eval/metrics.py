"""
Deterministik cevap metrikleri (Faz 6.2) — LLM-hakem YOK.

Plan gereği: exact/substring + token-F1 (SQuAD tarzı) + insan örneklem denetimi.
LLM-hakem bilinçli dışarıda (Self-NLI gibi önyargı/dalgalanma; sonuçlar tekrar-üretilebilir olmalı).
Türkçe-güvenli normalize (aksan/noktalama sadeleştirme); makalede aynı girdi → aynı skor.
"""
import re
import unicodedata
from collections import Counter
from typing import Dict, List

from src import config
from src.engine.rerank import char_ngrams, _containment

_ARTICLES = {"a", "an", "the"}


def normalize_text(s: str) -> str:
    """Küçült + aksan-fold (Türkçe-güvenli) + noktalama→boşluk + artikel at + boşluk sadeleştir."""
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = re.sub(r"[^\w\s]", " ", s)                 # noktalama/simge → boşluk (para/tarih için de)
    toks = [t for t in s.split() if t not in _ARTICLES]
    return " ".join(toks)


def exact_match(pred: str, golds: List[str]) -> float:
    """Normalize edilmiş tahmin, altın cevaplardan herhangi birine birebir eşitse 1.0."""
    p = normalize_text(pred)
    return 1.0 if any(p == normalize_text(g) for g in golds) else 0.0


def contains_match(pred: str, golds: List[str]) -> float:
    """Altın cevaplardan biri tahminin İÇİNDE geçiyorsa 1.0 (mevcut expect_any mantığının metriği)."""
    p = normalize_text(pred)
    return 1.0 if any(normalize_text(g) and normalize_text(g) in p for g in golds) else 0.0


def _f1(pred: str, gold: str) -> float:
    p = normalize_text(pred).split()
    g = normalize_text(gold).split()
    if not p or not g:
        return 1.0 if p == g else 0.0
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def token_f1(pred: str, golds: List[str]) -> float:
    """SQuAD tarzı token-örtüşme F1; birden çok altın cevapta en yükseğini alır."""
    return max((_f1(pred, g) for g in golds), default=0.0)


def score_answer(pred: str, golds: List[str]) -> Dict[str, float]:
    """Bir cevabı üç deterministik metrikle skorlar."""
    golds = [g for g in (golds or []) if (g or "").strip()]
    if not golds:
        return {"em": 0.0, "f1": 0.0, "contains": 0.0}
    return {"em": exact_match(pred, golds),
            "f1": round(token_f1(pred, golds), 4),
            "contains": contains_match(pred, golds)}


def aggregate(scores: List[Dict[str, float]]) -> Dict[str, float]:
    """Skor listesini ortalar (yüzde EM/contains, ortalama F1)."""
    n = len(scores)
    if not n:
        return {"n": 0, "em": 0.0, "f1": 0.0, "contains": 0.0}
    return {
        "n": n,
        "em": round(100 * sum(s["em"] for s in scores) / n, 1),
        "f1": round(100 * sum(s["f1"] for s in scores) / n, 1),
        "contains": round(100 * sum(s["contains"] for s in scores) / n, 1),
    }


def percentile(values: List[float], q: float) -> float:
    """Basit yüzdelik (p50/p95 gecikme için); boşsa 0."""
    if not values:
        return 0.0
    vs = sorted(values)
    idx = min(len(vs) - 1, max(0, int(round((q / 100.0) * (len(vs) - 1)))))
    return round(vs[idx], 3)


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
