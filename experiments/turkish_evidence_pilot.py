"""Deterministic CPU-only evidence-packing control, separate from the Aegis API."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from src.engine.rerank import lexical_scores


FIXTURE_PATH = Path(__file__).with_name("turkish_evidence_fixtures.json")
NULL_SEEDS = (0, 1, 2)
WORDS_PER_PASSAGE = 20
PASSAGES_PER_CONTEXT = 3
WORD_BUDGET = WORDS_PER_PASSAGE * PASSAGES_PER_CONTEXT


def group_map(document, salt=None):
    """Map leaves to parents; shuffle only within same-size parent groups in one document.

    The fixture schema fixes depth: document -> heading -> passage. Moving
    passage IDs among slots of equal-size groups preserves depth, per-seed
    candidate quota, and every parent capacity. Body and original order stay put.
    """
    buckets = defaultdict(list)
    for group, section in enumerate(document["sections"]):
        for passage in section["passages"]:
            buckets[len(section["passages"])].append((passage["id"], group))

    parents = {}
    for slots in buckets.values():
        ids = [passage_id for passage_id, _ in slots]
        if salt is not None:
            def shuffle_key(passage_id):
                key = f"{salt}:{document['id']}:{passage_id}".encode("utf-8")
                return hashlib.sha256(key).digest(), passage_id
            ids.sort(key=shuffle_key)
        parents.update((passage_id, group) for passage_id, (_, group) in zip(ids, slots))
    return parents


def _validate(fixture):
    documents = {}
    for document in fixture["documents"]:
        doc_id = document["id"]
        if doc_id in documents:
            raise ValueError(f"{doc_id}: duplicate document ID")
        sections = document["sections"]
        sizes = Counter(len(section["passages"]) for section in sections)
        if not sizes or min(sizes) < PASSAGES_PER_CONTEXT or max(sizes.values()) < 2:
            raise ValueError(f"{doc_id}: need packable groups and at least two groups of equal size")

        texts = {}
        for section in sections:
            for passage in section["passages"]:
                pid, body = passage["id"], passage["text"]
                if pid in texts or len(body.split()) != WORDS_PER_PASSAGE:
                    raise ValueError(f"{doc_id}/{pid}: duplicate ID or passage not {WORDS_PER_PASSAGE} words")
                texts[pid] = body
        documents[doc_id] = (document, texts)

    seen = set()
    for case in fixture["cases"]:
        required = case["required"]
        pack = documents.get(case["document_id"])
        if (case["id"] in seen or not pack or not 0 < len(required) <= PASSAGES_PER_CONTEXT
                or len(set(required)) != len(required) or not set(required) <= pack[1].keys()):
            raise ValueError(f"{case['id']}: invalid case ID, document, or required evidence")
        seen.add(case["id"])
    if not seen:
        raise ValueError("No answerable cases")
    return documents


def _same_parent(parents, seed):
    return {pid for pid, parent in parents.items() if pid != seed and parent == parents[seed]}


def _run_case(case, doc, texts):
    # Score once over every passage in this document, never over a mode-specific
    # subset (that would change BM25 IDF). Gold and headings are not scorer inputs.
    ids = list(texts)
    position = {pid: i for i, pid in enumerate(ids)}
    scores = lexical_scores(case["question"], list(texts.values()))
    ranked = sorted(ids, key=lambda pid: (-round(scores[position[pid]], 12), position[pid]))
    seed, *remainder = ranked
    tree = _same_parent(group_map(doc), seed)
    adjacent = sorted(remainder, key=lambda pid: (abs(position[pid] - position[seed]), position[pid]))
    modes = [("flat", None, set(remainder)), ("adjacent", None, set(adjacent[:len(tree)])),
             ("tree", None, tree)]
    modes.extend(("shuffle", salt, _same_parent(group_map(doc, salt), seed)) for salt in NULL_SEEDS)

    runs = []
    for mode, salt, candidates in modes:
        extras = [pid for pid in remainder if pid in candidates][:PASSAGES_PER_CONTEXT - 1]
        picked = [seed, *extras]
        words = len("\n\n".join(texts[pid] for pid in picked).split())
        if len(picked) != PASSAGES_PER_CONTEXT or words != WORD_BUDGET:
            raise ValueError(f"{case['id']}/{mode}: wrong passage count or budget; no skipped cases")
        covered = [pid for pid in case["required"] if pid in picked]
        runs.append({"mode": mode, "salt": salt, "candidate_count": len(candidates),
                     "picked": picked, "words": words, "covered": covered,
                     "full": len(covered) == len(case["required"])})
    return {**case, "seed": seed, "runs": runs}


def _summary(cases):
    counts = defaultdict(lambda: defaultdict(lambda: {"hits": 0, "trials": 0}))
    for case in cases:
        for run in case["runs"]:
            count = counts[run["mode"]][case["document_id"]]
            count["hits"] += int(run["full"])
            count["trials"] += 1
    return {
        mode: {"documents": dict(by_doc),
               "macro_full": sum(c["hits"] / c["trials"] for c in by_doc.values()) / len(by_doc)}
        for mode, by_doc in counts.items()
    }


def _missing_diagnostics(fixture, trials, documents):
    by_id = {case["id"]: case for case in trials}
    diagnostics = []
    for pair in fixture["missing_pairs"]:
        source = by_id.get(pair["paired_with"])
        omitted = pair["omitted"]
        if source is None or omitted not in source["required"]:
            raise ValueError(f"Invalid missing pair: {pair}")
        required = set(source["required"])
        remaining_ids = documents[source["document_id"]][1].keys() - {omitted}
        diagnostics.append({**pair, "available_required": sorted(required & remaining_ids),
                            "full_with_all_remaining": required <= remaining_ids})
    return diagnostics


def evaluate(fixture):
    documents = _validate(fixture)
    cases = [_run_case(case, *documents[case["document_id"]]) for case in fixture["cases"]]
    return {
        "budget_words": WORD_BUDGET,
        "passage_count": PASSAGES_PER_CONTEXT,
        "null_seeds": list(NULL_SEEDS),
        "cases": cases,
        "summary": {
            "all_answerable": _summary(cases),
            "multi_evidence": _summary(c for c in cases if len(c["required"]) > 1),
        },
        "missing_diagnostics": _missing_diagnostics(fixture, cases, documents),
    }


def main():
    raw = FIXTURE_PATH.read_bytes()
    report = evaluate(json.loads(raw))
    report["fixture_sha256"] = hashlib.sha256(raw).hexdigest()
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
