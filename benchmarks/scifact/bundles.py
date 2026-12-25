"""Compare equal-size evidence bundles on the previously explored SciFact dev split."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from run import examples_from_records, read_jsonl
from sourcetracker.embed import get_embedder
from sourcetracker.evidence import METHODS, select_bundle


def rationale_sets(claims):
    """Keep alternative annotated rationales separate, rather than unioning them."""
    return {
        (c["id"], int(doc)): [set(r["sentences"]) for r in rationales if r["sentences"]]
        for c in claims for doc, rationales in c["evidence"].items()
    }


def evidence_metrics(rows, key):
    judged = [r for r in rows if r["rationales"]]
    multi = [r for r in judged if all(len(s) > 1 for s in r["rationales"])]

    def summarize(items):
        any_hits, complete, recall, precision = [], [], [], []
        for item in items:
            selected = set(item[key])
            gold = [set(r) for r in item["rationales"]]
            union = set.union(*gold)
            any_hits.append(bool(selected & union))
            complete.append(any(r <= selected for r in gold))
            # Best recall across alternative valid rationales.
            recall.append(max(len(selected & r) / len(r) for r in gold))
            precision.append(len(selected & union) / len(selected) if selected else 0.0)
        def avg(vals):
            return sum(vals) / len(vals) if vals else None
        return {
            "pairs": len(items),
            "any_gold": avg(any_hits),
            "complete_rationale": avg(complete),
            "best_rationale_recall": avg(recall),
            "union_precision": avg(precision),
        }

    return {"all_evidence_bearing": summarize(judged), "multi_sentence_only": summarize(multi)}


def evaluate(claims, docs, embedder, size):
    samples = examples_from_records(claims, docs)
    if not samples:
        raise ValueError("No cited pairs")
    gold = rationale_sets(claims)
    ctexts = {r["claim_id"]: r["claim"] for r in samples}
    vectors = dict(zip(ctexts, embedder.encode(list(ctexts.values()))))
    doc_ids = sorted({r["doc_id"] for r in samples})
    flat = [s for d in doc_ids for s in docs[d]["abstract"]]
    embeddings = embedder.encode(flat)
    by_doc = {}
    offset = 0
    for d in doc_ids:
        n = len(docs[d]["abstract"])
        by_doc[d] = embeddings[offset:offset+n]
        offset += n
    rows = []
    for row in samples:
        sentences = docs[row["doc_id"]]["abstract"]
        scores = by_doc[row["doc_id"]] @ vectors[row["claim_id"]]
        item = {
            "claim_id": row["claim_id"], "doc_id": row["doc_id"], "label": row["label"],
            "rationales": [sorted(r) for r in gold.get((row["claim_id"], row["doc_id"]), [])],
        }
        for method in METHODS:
            item[method] = select_bundle(row["claim"], sentences, scores, size=size, method=method)
        rows.append(item)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--claims", type=Path, required=True)
    parser.add_argument("--embedder", choices=("hashing", "minilm"), required=True)
    parser.add_argument("--size", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.size <= 0:
        parser.error("--size must be positive")
    if args.embedder == "minilm":
        import torch
        torch.set_num_threads(2)
    documents = {d["doc_id"]: d for d in read_jsonl(args.corpus)}
    rows = evaluate(read_jsonl(args.claims), documents, get_embedder(args.embedder), args.size)
    report = {
        "embedder": args.embedder, "size": args.size, "pairs": len(rows),
        "methods": {method: evidence_metrics(rows, method) for method in METHODS},
        "inputs_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.corpus, args.claims)},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    args.output.with_suffix(".pairs.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
