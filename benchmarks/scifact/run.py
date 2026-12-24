"""Evaluate known-document claim validation on the published SciFact dev split.

Each sentence of a cited abstract is treated as one passage. This reproduces
the sentence-level cosine ranking used by SourceTracker without building a
large global repetition graph. Never use gold rationales for ranking.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from sourcetracker.embed import get_embedder
from sourcetracker.numeric import numerical_disagreement


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def examples_from_records(claims, documents):
    """Evaluate each distinct cited claim/document pair, including no evidence."""
    samples = []
    for claim in claims:
        for doc_id in sorted(set(claim["cited_doc_ids"])):
            if doc_id not in documents:
                raise ValueError(f"Missing cited abstract {doc_id}")
            rationales = claim["evidence"].get(str(doc_id), [])
            labels = {r["label"] for r in rationales}
            if len(labels) > 1:
                raise ValueError(f"Ambiguous label for {claim['id']}, {doc_id}")
            label = next(iter(labels), "NO_EVIDENCE")
            if label not in {"SUPPORT", "CONTRADICT", "NO_EVIDENCE"}:
                raise ValueError(f"Unknown label {label}")
            gold = sorted({i for r in rationales for i in r["sentences"]})
            sentences = documents[doc_id]["abstract"]
            if not sentences or any(i < 0 or i >= len(sentences) for i in gold):
                raise ValueError(f"Invalid evidence index for {doc_id}")
            samples.append({
                "claim_id": claim["id"], "doc_id": doc_id,
                "claim": claim["claim"], "label": label,
                "gold": gold,
            })
    return samples


def rank_candidates(samples, documents, embedder):
    """Cache embeddings for each cited abstract; tie-break by sentence order."""
    claims = {}
    for row in samples:
        claims[row["claim_id"]] = row["claim"]
    ids = list(claims)
    claim_vectors = dict(zip(ids, embedder.encode([claims[i] for i in ids])))
    doc_ids = sorted({row["doc_id"] for row in samples})
    flat = [s for d in doc_ids for s in documents[d]["abstract"]]
    vectors = embedder.encode(flat)
    by_doc = {}
    offset = 0
    for d in doc_ids:
        n = len(documents[d]["abstract"])
        by_doc[d] = vectors[offset:offset+n]
        offset += n
    output = []
    for row in samples:
        sentences = documents[row["doc_id"]]["abstract"]
        scores = by_doc[row["doc_id"]] @ claim_vectors[row["claim_id"]]
        ranking = np.argsort(-scores, kind="stable").tolist()
        best = ranking[0]
        passed = float(scores[best]) >= embedder.thresholds.match
        guard = numerical_disagreement(row["claim"], sentences[best])
        output.append({
            **row, "ranking": ranking, "score": float(scores[best]),
            "similarity_support": bool(passed),
            "guard_support": bool(passed and not guard),
        })
    return output


def inference_predictions(rows, documents, cross_encoder, top_k=3):
    """Classify the top retrieved sentences in original document order."""
    pairs = []
    for row in rows:
        sentences = documents[row["doc_id"]]["abstract"]
        evidence = " ".join(sentences[i] for i in sorted(row["ranking"][:top_k]))
        pairs.append((evidence, row["claim"]))  # premise, hypothesis
    scores = np.asarray(cross_encoder.predict(pairs, batch_size=16, show_progress_bar=True))
    labels = ("CONTRADICT", "SUPPORT", "NO_EVIDENCE")  # published model card order
    if scores.shape != (len(rows), len(labels)):
        raise ValueError(f"Unexpected NLI output shape: {scores.shape}")
    for row, pred in zip(rows, np.argmax(scores, axis=1)):
        row["nli_label"] = labels[int(pred)]
        row["nli_support"] = bool(labels[int(pred)] == "SUPPORT")


def metric(rows, key):
    truth = [r["label"] != "SUPPORT" for r in rows]
    pred = [not r[key] for r in rows]
    tp = sum(t and p for t, p in zip(truth, pred))
    fp = sum(not t and p for t, p in zip(truth, pred))
    fn = sum(t and not p for t, p in zip(truth, pred))
    tn = sum(not t and not p for t, p in zip(truth, pred))
    def divide(a, b):
        return a / b if b else None
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": divide(tp, tp + fp), "recall": divide(tp, tp + fn),
        "f1": divide(2 * tp, 2 * tp + fp + fn),
        "accuracy": divide(tp + tn, len(rows)),
        "contradiction_recall": divide(
            sum(r["label"] == "CONTRADICT" and not r[key] for r in rows),
            sum(r["label"] == "CONTRADICT" for r in rows),
        ),
        "no_evidence_recall": divide(
            sum(r["label"] == "NO_EVIDENCE" and not r[key] for r in rows),
            sum(r["label"] == "NO_EVIDENCE" for r in rows),
        ),
    }


def summarize(rows):
    ranks = [
        min(i + 1 for i, x in enumerate(r["ranking"]) if x in r["gold"])
        for r in rows if r["gold"]
    ]
    keys = ["similarity_support", "guard_support"]
    if rows and "nli_support" in rows[0]:
        keys.append("nli_support")
    return {
        "pairs": len(rows),
        "claims": len({r["claim_id"] for r in rows}),
        "labels": dict(Counter(r["label"] for r in rows)),
        "retrieval": {
            "labeled_pairs": len(ranks),
            "top1": sum(r == 1 for r in ranks) / len(ranks) if ranks else None,
            "recall_at_3": sum(r <= 3 for r in ranks) / len(ranks) if ranks else None,
            "mrr": sum(1 / r for r in ranks) / len(ranks) if ranks else None,
        },
        "unsupported_flags": {key: metric(rows, key) for key in keys},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--claims", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--embedder", choices=("hashing", "minilm"), required=True)
    parser.add_argument("--nli", action="store_true")
    args = parser.parse_args()

    documents = {d["doc_id"]: d for d in read_jsonl(args.corpus)}
    samples = examples_from_records(read_jsonl(args.claims), documents)
    if not samples:
        raise ValueError("No labeled cited pairs")
    if args.embedder == "minilm" or args.nli:
        import torch
        torch.set_num_threads(2)
    embedder = get_embedder(args.embedder)
    rows = rank_candidates(samples, documents, embedder)
    if args.nli:
        from sentence_transformers import CrossEncoder
        inference_predictions(rows, documents, CrossEncoder(
            "cross-encoder/nli-deberta-v3-small", device="cpu", max_length=512
        ))
    report = summarize(rows)
    report["embedder"] = args.embedder
    report["match_threshold"] = embedder.thresholds.match
    report["nli_model"] = "cross-encoder/nli-deberta-v3-small" if args.nli else None
    report["inputs_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (args.corpus, args.claims)
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    # Stable identifiers, scores and labels only; no copyrighted abstracts in results.
    details = [{k: v for k, v in r.items() if k != "claim"} for r in rows]
    args.output.with_suffix(".pairs.json").write_text(json.dumps(details, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
