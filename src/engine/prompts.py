"""
Dil-adaptif prompt şablonları (Faz 6.1) — İngilizce benchmark'ın ön koşulu.

Tüm LLM prompt'ları (descent / sentez / özet / yoğunlaştırma / belge-seçim) TR ve EN
sürümleriyle burada toplanır. Dil `config.LANG` ile zorlanır ("tr"/"en") ya da "auto"
ise sorgu/metin dilinden sezgisel algılanır (bağımsız, stemmer/dış-paket yok).

TR şablonları mevcut davranışı korumak için birebir taşınmıştır; core engine bu modüle
delege eder (prompt'lar tek yerde = paper için ayarlanabilir).
"""
import re

from src import config

# Türkçe'ye özgü harfler + sık işlev sözcükleri (dil sinyali; kısa sorguda bile ayırt eder).
_TR_DIACRITICS = set("çğıöşüÇĞİÖŞÜ")
_TR_STOP = {"ve", "bir", "bu", "ile", "için", "ne", "nedir", "nasıl", "mi", "mı", "mu", "mü",
            "da", "de", "olan", "olarak", "değil", "hangi", "kaç", "neden", "belge", "belgede"}
_EN_STOP = {"the", "what", "how", "is", "are", "and", "of", "to", "in", "which", "does", "do",
            "for", "a", "an", "with", "on", "why", "when", "who", "document", "according"}


def detect_lang(text: str) -> str:
    """Metni 'tr' veya 'en' olarak sınıflar. Belirsizde 'tr' (proje varsayılanı)."""
    t = (text or "").lower()
    if any(c in _TR_DIACRITICS for c in t):
        return "tr"
    words = set(re.findall(r"[a-zçğıöşü]+", t))
    tr = len(words & _TR_STOP)
    en = len(words & _EN_STOP)
    return "en" if en > tr else "tr"


def resolve_lang(*texts: str) -> str:
    """
    Etkin dili çözer: `config.LANG` "tr"/"en" ise onu döndürür; "auto" ise verilen
    metin(ler)den algılar. Benchmark koşusunda `AEGIS_LANG=en` ile deterministik zorlanır.
    """
    lang = (config.LANG or "auto").lower()
    if lang in ("tr", "en"):
        return lang
    return detect_lang(" ".join(t for t in texts if t))


# Descent frontier'ında düğüm etiketleri (main.py satırları bunlarla kurar).
LABELS = {
    "tr": {"has_children": "alt-başlıkları var", "leaf": "yaprak", "summary": "özet", "match": "uyuşma"},
    "en": {"has_children": "has subsections", "leaf": "leaf", "summary": "summary", "match": "match"},
}


def descent(query: str, tree_text: str, lang: str) -> str:
    if lang == "en":
        return f"""You will be given the headings (with summaries) at one level of a document and a user question.
Your task: decide which headings to DESCEND into (look at their subsections) and which to
directly READ (select) in order to answer the question.

HEADINGS:
{tree_text}

USER QUESTION:
"{query}"

INSTRUCTIONS:
1. Add headings whose content may directly answer the question to "select".
2. Add relevant headings that need deeper inspection (have subsections) to "descend".
3. For comparison/listing questions, select ALL relevant headings.
4. If none are relevant, leave both lists empty and give confidence "LOW".
5. Return ONLY this JSON, no other text:
{{"select": [id, ...], "descend": [id, ...], "confidence": "HIGH|MEDIUM|LOW"}}"""
    return f"""Sana bir belgenin bir seviyesindeki başlıklar (özetleriyle) ve bir kullanıcı sorusu verilecek.
Görevin: soruyu yanıtlamak için hangi başlıklara İNMEK (descend; alt-başlıklarına bakmak) ve
hangilerini doğrudan OKUMAK (select) gerektiğine karar vermektir.

BAŞLIKLAR:
{tree_text}

KULLANICI SORUSU:
"{query}"

YÖNERGELER:
1. Cevabın doğrudan içinde olabileceği başlıkları "select"e ekle.
2. İlgili ama daha derine inilmesi gereken (alt-başlığı olan) başlıkları "descend"e ekle.
3. Karşılaştırma/listeleme sorularında ilgili TÜM başlıkları seç.
4. Hiçbiri ilgili değilse iki listeyi de boş bırak ve confidence "LOW" ver.
5. SADECE şu JSON'u döndür, başka hiçbir metin ekleme:
{{"select": [id, ...], "descend": [id, ...], "confidence": "HIGH|MEDIUM|LOW"}}"""


def synthesis(query: str, final_context: str, lang: str) -> str:
    if lang == "en":
        return f"""You will be given selected context (summaries + passages) from a document and a question.
Your task is to answer the question directly and in English, based ONLY on the context.

CONTEXT:
{final_context}

QUESTION:
"{query}"

RULES:
1. Use only facts from the context; do NOT make up anything absent from it.
2. If the information is not in the context, clearly say "This information is not in the document."
3. Indicate your source in parentheses (section path and page if available).
4. Write the answer directly; avoid meta-phrases like "according to the context/instructions".
"""
    return f"""Sana bir belgeden seçilmiş bağlam (özetler + pasajlar) ve bir soru verilecek.
Görevin, YALNIZCA bağlamdaki bilgilere dayanarak soruyu Türkçe ve doğrudan yanıtlamak.

BAĞLAM:
{final_context}

SORU:
"{query}"

KURALLAR:
1. Sadece bağlamdaki gerçekleri kullan; bağlamda olmayan bir şeyi UYDURMA.
2. Bilgi bağlamda yoksa açıkça "Belgede bu bilgi bulunmuyor." de.
3. Atıf yaptığın yeri parantez içinde belirt (bölüm yolu ve varsa sayfa).
4. Doğrudan cevabı yaz; "bağlama göre", "yönergelere göre" gibi meta-ifadeleri kullanma.
"""


def condense(query: str, convo: str, lang: str) -> str:
    if lang == "en":
        return f"""Below is a conversation history and the user's last question. The last question may
refer to the earlier conversation ("well, what is it for?"). Your task: rewrite the last
question into a SINGLE STANDALONE question understandable without the history. Add no new
information, only substitute the needed context. Return ONLY the rewritten question.

CONVERSATION HISTORY:
{convo}

LAST QUESTION:
"{query}"

STANDALONE QUESTION:"""
    return f"""Aşağıda bir sohbet geçmişi ve kullanıcının son sorusu var. Son soru önceki
konuşmaya gönderme yapıyor olabilir ("peki o ne işe yarar?" gibi). Görevin: son soruyu,
geçmişe bakmadan tek başına anlaşılabilecek BAĞIMSIZ tek bir soruya dönüştürmek.
Yeni bilgi ekleme, yalnızca gerekli bağlamı yerine koy. SADECE yeniden yazılmış soruyu döndür.

SOHBET GEÇMİŞİ:
{convo}

SON SORU:
"{query}"

BAĞIMSIZ SORU:"""


def doc_selection(query: str, docs_text: str, lang: str) -> str:
    if lang == "en":
        return f"""There are multiple documents. Decide which document(s) to consult to answer the user's
question. Select ALL relevant documents; for comparison questions select several. If none is
clearly irrelevant, selecting all is safe.

DOCUMENTS:
{docs_text}

QUESTION:
"{query}"

Return ONLY this JSON, no other text:
{{"documents": [id, ...]}}"""
    return f"""Birden fazla belge var. Kullanıcı sorusunu yanıtlamak için hangi belge(ler)e
bakmak gerektiğine karar ver. İlgili TÜM belgeleri seç; karşılaştırma sorularında birden
çok belge seç. Hiçbiri açıkça alakasız değilse hepsini seçmek güvenlidir.

BELGELER:
{docs_text}

SORU:
"{query}"

SADECE şu JSON'u döndür, başka metin ekleme:
{{"documents": [id, ...]}}"""


def summary(heading: str, content: str, lang: str) -> str:
    if lang == "en":
        return ("Summarize the following section in one objective sentence, in English. "
                "Write only the summary, no other explanation.\n\n"
                f"HEADING: {heading}\n\nTEXT:\n{content[:2000]}")
    return ("Aşağıdaki bölümü tek cümlede, Türkçe ve nesnel biçimde özetle. "
            "Sadece özeti yaz, başka açıklama ekleme.\n\n"
            f"BAŞLIK: {heading}\n\nMETİN:\n{content[:2000]}")


# Extractive (LLM'siz) yedek cevabın başlığı — dil-adaptif.
EXTRACTIVE_HEADER = {
    "tr": "**(LLM yanıtı üretilemedi — belgeden ilgili bölümler)**",
    "en": "**(No LLM answer produced — relevant sections from the document)**",
}
EXTRACTIVE_EMPTY = {
    "tr": "Belgede bu soruyla ilgili bilgi bulunamadı.",
    "en": "No information related to this question was found in the document.",
}
