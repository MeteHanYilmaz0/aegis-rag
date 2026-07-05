"""
Standart bir dataset'ten Aegis golden_set.json üretir (Faz 6.2 orkestratörü).

Belgeleri Aegis'e OFFLINE indeksler (backend gerekmez; DBManager doğrudan) → doc_key→document_id
eşlemesi kurar → soruları golden_set girdilerine çevirir. Embedding için Ollama (veya yapılandırılmış
sağlayıcı) çalışıyor olmalı.

Kullanım:
    # QASPER: belgeler dataset'in İÇİNDE (full_text) → kendi kendine yeterli
    python tools/build_golden_from_dataset.py qasper path/to/qasper_dev.json

    # FinanceBench: PDF'ler ayrı indirilmeli (--pdf-dir); doc_name.pdf beklenir
    python tools/build_golden_from_dataset.py financebench path/to/financebench.jsonl --pdf-dir ./fb_pdfs

    # Seçenekler: --limit N (ilk N belge), --out özel çıktı yolu
Çıktı (varsayılan): tests/golden_set.json  →  sonra:  aegis serve  +  aegis bench
"""
import argparse
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src import config
from src.eval import datasets
from src.parser.toc_extractor import TOCExtractor
from src.database.db_manager import DBManager

DEFAULT_OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "tests", "golden_set.json"))


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _index_markdown(db, doc_key, markdown):
    """Markdown metnini ağaca çevirip indeksler → document_id."""
    raw = TOCExtractor.extract_toc_tree(markdown)
    nodes = TOCExtractor.finalize_tree(raw, config.MAX_TREE_DEPTH)
    # add_document file_path'i yalnız referanstır; sentetik ad yeterli.
    return db.add_document(f"{doc_key}.md", f"dataset://{doc_key}", nodes)


def _index_pdf(db, doc_key, pdf_path):
    nodes = TOCExtractor.extract_tree(pdf_path)
    return db.add_document(os.path.basename(pdf_path), os.path.abspath(pdf_path), nodes)


def main():
    ap = argparse.ArgumentParser(description="Dataset -> Aegis golden_set.json (indeksle + esle)")
    ap.add_argument("dataset", choices=["qasper", "financebench"])
    ap.add_argument("path", help="dataset dosyası (qasper: .json, financebench: .jsonl)")
    ap.add_argument("--pdf-dir", default=None, help="FinanceBench PDF klasörü (doc_name.pdf)")
    ap.add_argument("--limit", type=int, default=None, help="yalnız ilk N belgeyi indeksle")
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()

    db = DBManager()

    if args.dataset == "qasper":
        data = json.load(open(args.path, encoding="utf-8"))
        records = datasets.load_qasper(data)
        # Belge kaynağı: paper full_text → markdown
        md_map = {pid: datasets.qasper_paper_markdown(paper) for pid, paper in data.items()}
        keys = list(dict.fromkeys(r.doc_key for r in records))
        if args.limit:
            keys = keys[:args.limit]
        doc_id_map = {}
        for i, key in enumerate(keys, 1):
            md = md_map.get(key)
            if not md:
                continue
            doc_id_map[key] = _index_markdown(db, key, md)
            print(f"  [{i}/{len(keys)}] indekslendi: {key} -> id={doc_id_map[key]}")
    else:  # financebench
        if not args.pdf_dir:
            print("[!] FinanceBench için --pdf-dir gerekli (doc_name.pdf).", file=sys.stderr)
            sys.exit(1)
        rows = _read_jsonl(args.path)
        records = datasets.load_financebench(rows)
        keys = list(dict.fromkeys(r.doc_key for r in records))
        if args.limit:
            keys = keys[:args.limit]
        doc_id_map = {}
        for i, key in enumerate(keys, 1):
            pdf_path = os.path.join(args.pdf_dir, f"{key}.pdf")
            if not os.path.isfile(pdf_path):
                print(f"  [{i}/{len(keys)}] ATLANDI (PDF yok): {pdf_path}")
                continue
            doc_id_map[key] = _index_pdf(db, key, pdf_path)
            print(f"  [{i}/{len(keys)}] indekslendi: {key} -> id={doc_id_map[key]}")

    golden = datasets.to_golden_set(records, doc_id_map)
    json.dump(golden, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n[OK] {len(golden)} soru, {len(doc_id_map)} belge -> {args.out}")
    print("Sonraki: `aegis serve` (ayrı terminal) + `aegis bench --ablation`  (AEGIS_LANG=en önerilir)")


if __name__ == "__main__":
    main()
