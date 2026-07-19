"""
Aegis konsol komutları — `pyproject.toml [project.scripts]` bunları `aegis`'e bağlar:

    aegis serve                 # API sunucusunu başlat (uvicorn)
    aegis index <dosya>         # bir belgeyi offline indeksle (backend gerekmez)
    aegis bench [--ablation]    # golden-set benchmark (çalışan backend gerekir)

Motor sözleşmelerine bağımlıdır; somut model/parser adı bilmez (config'ten okunur).
"""
import argparse
import os
import sys


def _serve(args):
    import uvicorn
    from src import config
    uvicorn.run(
        "src.backend.main:app",
        host=args.host or config.BACKEND_HOST,
        port=args.port or config.BACKEND_PORT,
        reload=args.reload,
    )


def _index(args):
    from src import config
    from src.parser.toc_extractor import TOCExtractor
    from src.database.db_manager import DBManager

    path = args.file
    if not os.path.isfile(path):
        print(f"HATA: dosya bulunamadı: {path}", file=sys.stderr)
        sys.exit(1)

    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        nodes = TOCExtractor.extract_tree(path)
    else:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            markdown = f.read()
        raw = TOCExtractor.extract_toc_tree(markdown)
        nodes = TOCExtractor.finalize_tree(raw, config.MAX_TREE_DEPTH)

    db = DBManager()
    doc_id = db.add_document(os.path.basename(path), os.path.abspath(path), nodes)
    print(f"İndekslendi: document_id={doc_id}, {len(nodes)} düğüm — {path}")


def _bench(args):
    import runpy
    bench_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "tests", "benchmark_suite.py"))
    flags = (["--ablation"] if args.ablation else []) + (["--chain"] if args.chain else [])
    sys.argv = ["benchmark_suite.py"] + flags
    runpy.run_path(bench_path, run_name="__main__")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="aegis", description="Aegis RAG — parser/model-agnostik belge motoru")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_serve = sub.add_parser("serve", help="API sunucusunu başlat")
    p_serve.add_argument("--host", default=None)
    p_serve.add_argument("--port", type=int, default=None)
    p_serve.add_argument("--reload", action="store_true")
    p_serve.set_defaults(func=_serve)

    p_index = sub.add_parser("index", help="Bir belgeyi offline indeksle")
    p_index.add_argument("file", help="PDF/MD/TXT dosya yolu")
    p_index.set_defaults(func=_index)

    p_bench = sub.add_parser("bench", help="Golden-set benchmark (çalışan backend gerekir)")
    p_bench.add_argument("--ablation", action="store_true", help="Aegis vs saf RAG karşılaştırması")
    p_bench.add_argument("--chain", action="store_true",
                         help="Ablation ZİNCİRİ: saf RAG -> +agac -> +cift-hat -> +isi-yayilimi -> tam")
    p_bench.set_defaults(func=_bench)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
