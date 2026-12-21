"""Flat RAG's final passage-selection boundary; no DB, embedder or generator required."""
from dataclasses import dataclass

from src import config


def calculate_approx_tokens(text: str) -> int:
    """Metnin yaklaşık token boyutunu hesaplar (Türkçe için kelime * oran)."""
    words = len(text.split())
    return int(words * config.TOKEN_PER_WORD)


def passage_block(res: dict, label: str = "Pasaj") -> str:
    """Bir arama sonucunu alıntılı bağlam bloğuna çevirir (bölüm yolu + varsa sayfa)."""
    meta = res["metadata"]
    page = meta.get("start_page")
    page_str = f", s.{page}" if page and page != -1 else ""
    return f"--- {label} ({meta.get('path', 'Genel')}{page_str}) ---\n{res['content']}"


@dataclass(frozen=True)
class PackedPassage:
    block: str             # actual synthesis text incl. citation
    body: str              # verbatim passage only (no generated citation)
    document_id: int | None


def pack_flat(ranked: list[dict], budget: int, limit: int) -> tuple[list[PackedPassage], int]:
    """Preserve rank order; stop at the first whole, citation-included block that does not fit."""
    packed, tokens = [], 0
    for idx, hit in enumerate(ranked[:limit]):
        block = passage_block(hit, f"Pasaj #{idx + 1}")
        cost = calculate_approx_tokens(block)
        if tokens + cost > budget:
            break
        packed.append(PackedPassage(block, hit["content"], hit["metadata"].get("document_id")))
        tokens += cost
    return packed, tokens
