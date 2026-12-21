"""Replay flat RAG's final packer and audit verbatim evidence without model calls."""
import argparse
from collections import Counter
import json
from pathlib import Path

from src.engine.packing import pack_flat


def _by_source(sources):
    by_key, ids = {}, set()
    for source in sources:
        key = (source["dataset"], source["doc_key"])
        did = source["document_id"]
        if not all(isinstance(k, str) and k for k in key) or type(did) is not int:
            raise ValueError("expected (dataset, doc_key) strings and integer document_id")
        if not isinstance(source["text"], str) or key in by_key or did in ids:
            raise ValueError("expected unique document bindings with indexed source text")
        by_key[key] = source
        ids.add(did)
    return by_key


def _score_label(span, source, passages):
    if not isinstance(span, str) or not span.strip():
        return {"status": "missing_label"}
    if source is None:
        return {"status": "unmapped_source"}
    text = source["text"]
    start = text.find(span)
    if start < 0:
        return {"status": "unmapped_span"}
    if text.find(span, start + 1) >= 0:  # overlapping occurrences also count
        return {"status": "ambiguous_span"}
    hit = any(span in p.body for p in passages if p.document_id == source["document_id"])
    return {"status": "hit" if hit else "miss", "start": start, "end": start + len(span)}


def evaluate(snapshot):
    """Gold never enters the packer. Return per-label scores; never infer answer sufficiency."""
    sources = _by_source(snapshot["sources"])
    by_id = {s["document_id"]: s["text"] for s in sources.values()}
    budget, limit = snapshot["budget"], snapshot["passage_limit"]
    if any(type(x) is not int or x < 0 for x in (budget, limit)):
        raise ValueError("budget and passage_limit must be nonnegative integers")
    rows, totals = [], Counter()
    for case in snapshot["cases"]:
        packed, used = pack_flat(case["ranked"], budget, limit)
        for p in packed:
            if type(p.document_id) is not int or p.document_id not in by_id:
                raise ValueError("packed passage lacks a bound source document")
            if not isinstance(p.body, str) or not p.body or p.body not in by_id[p.document_id]:
                raise ValueError("packed passage is not verbatim in its bound source")
        gold = case["golden"]
        labels = gold.get("evidence_labels", {})
        key = labels.get("doc_key")
        doc = sources.get((gold["dataset"], key))
        if doc is not None and (type(gold["document_id"]) is not int
                                or doc["document_id"] != gold["document_id"]):
            raise ValueError("stable source key does not match golden document_id")
        spans = labels.get("spans", [])
        if not isinstance(spans, list):
            raise ValueError("evidence spans must be a list")
        results = [_score_label(span, doc, packed) for span in spans]
        counts = Counter(r["status"] for r in results)
        totals.update(counts)
        if counts["hit"]:
            status = "hit"
        elif not results:
            status = "no_labels"
        elif counts["miss"] == len(results):
            status = "miss"
        else:
            status = "unresolved"
        rows.append({"query": gold["query"], "dataset": gold["dataset"], "doc_key": key,
                     "any_label": status, "labels": results, "packed_passages": len(packed),
                     "used_approx_tokens": used})
    return {"budget_approx_tokens": budget, "passage_limit": limit,
            "label_counts": dict(totals), "cases": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    args = parser.parse_args()
    try:
        data = json.loads(args.snapshot.read_text(encoding="utf-8"))
        report = evaluate(data)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.exit(2, f"invalid snapshot: {exc}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
