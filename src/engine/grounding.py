"""
Grounded-citation doğrulayıcı (Faz 6.3) — deterministik, LLM'siz.

Bir sentez cevabının her cümlesinin, verilen bağlam pasajlarınca ne kadar DESTEKLENDİĞİNİ
karakter n-gram örtüşmesiyle (containment) ölçer. Örtüşme eşik altındaysa cümle "desteksiz"
(potansiyel halüsinasyon) işaretlenir. Dil-bağımsızdır (eklemeli dillerde kök eşleşmesi;
stemmer/dış-paket yok — `engine.rerank` altyapısını paylaşır).

NEDEN LLM'siz: Self-NLI testlerde YANLIŞ cevaplara "CONSISTENT" dedi (güvenilmezdi, kaldırıldı).
Bu araç deterministiktir: aynı girdi → aynı çıktı, hakem-modeli önyargısı yok. Paper'da
"grounded-citation" metriği + isteğe bağlı desteksiz-cümle düşürme için kullanılır.
"""
import re
from typing import Dict, List

from src import config
from src.engine.rerank import char_ngrams, _containment


def split_sentences(text: str) -> List[str]:
    """Metni cümlelere böler (nokta/soru/ünlem + boşluk). Boş parçalar atılır."""
    parts = re.split(r"(?<=[.!?])\s+", (text or "").strip())
    return [p.strip() for p in parts if p and p.strip()]


def sentence_support(sentence: str, context_grams: set) -> float:
    """
    Cümlenin karakter n-gram'larının ne kadarı bağlamda geçiyor [0,1] (containment).
    Yüksek = bağlamdan türemiş (grounded); düşük = bağlamda karşılığı yok (halüsinasyon riski).
    """
    return _containment(char_ngrams(sentence), context_grams)


def check_grounding(answer: str, context: str, threshold: float = None) -> Dict:
    """
    Cevabı bağlama karşı doğrular. Döner:
      {supported_ratio, sentences: [{text, score, supported}], unsupported: [text, ...], threshold}
    `context` = sentezi besleyen tüm pasajların birleşik metni.
    """
    threshold = config.GROUNDING_MIN_OVERLAP if threshold is None else threshold
    context_grams = char_ngrams(context)
    sentences = split_sentences(answer)
    rows, unsupported = [], []
    for s in sentences:
        score = round(sentence_support(s, context_grams), 4)
        ok = score >= threshold
        rows.append({"text": s, "score": score, "supported": ok})
        if not ok:
            unsupported.append(s)
    supported_ratio = round((len(sentences) - len(unsupported)) / len(sentences), 4) if sentences else 1.0
    return {"supported_ratio": supported_ratio, "sentences": rows,
            "unsupported": unsupported, "threshold": threshold}


def filter_unsupported(answer: str, context: str, threshold: float = None,
                       mark: bool = True) -> str:
    """
    Desteksiz cümleleri düşürür (veya `mark=True` ile ⚠ ile işaretler). Tüm cümleler desteksizse
    (örn. çok kısa/atipik cevap) cevabı olduğu gibi bırakır (aşırı-agresif budamayı önle).
    """
    report = check_grounding(answer, context, threshold)
    rows = report["sentences"]
    if not rows or all(not r["supported"] for r in rows):
        return answer
    out = []
    for r in rows:
        if r["supported"]:
            out.append(r["text"])
        elif mark:
            out.append(f"{r['text']} ⚠")
    return " ".join(out)
