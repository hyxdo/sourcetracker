"""Fit a selective citation verifier on SciFact train, with untouched grouped test.

The previously explored development split is excluded from this experiment.
No document or claim may cross the fit/calibration/test boundaries.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from run import examples_from_records, metric, rank_candidates, read_jsonl
from sourcetracker.embed import get_embedder

SEED = 27
TARGET_PRECISION = 0.85
MIN_DECISIONS = 10
MODEL = "cross-encoder/nli-deberta-v3-small"


def partition(samples, seed=SEED):
    """Split claim-document connected components, never individual pairs."""
    parents = {}

    def root(x):
        parents.setdefault(x, x)
        while parents[x] != x:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x

    for row in samples:
        a, b = root(("claim", row["claim_id"])), root(("doc", row["doc_id"]))
        parents[a] = b
    groups = defaultdict(list)
    for row in samples:
        groups[root(("claim", row["claim_id"]))].append(row)
    components = list(groups.values())
    random.Random(seed).shuffle(components)
    components.sort(key=len, reverse=True)
    targets = [0.60 * len(samples), 0.20 * len(samples), 0.20 * len(samples)]
    parts = [[], [], []]
    for group in components:
        # Fill the split furthest below its target in proportional terms.
        i = min(range(3), key=lambda j: (len(parts[j]) + len(group)) / targets[j])
        parts[i].extend(group)
    for i in range(3):
        for j in range(i):
            for key in ("claim_id", "doc_id"):
                assert not ({r[key] for r in parts[i]} & {r[key] for r in parts[j]})
    return parts


def score_nli(rows, documents, model):
    import torch

    pairs = []
    for row in rows:
        sentences = documents[row["doc_id"]]["abstract"]
        evidence = " ".join(sentences[i] for i in sorted(row["ranking"][:3]))
        pairs.append((evidence, row["claim"]))
    scores = np.asarray(model.predict(
        pairs, batch_size=16, show_progress_bar=True,
        activation_fct=torch.nn.Identity(),
    ), dtype=float)
    if scores.shape != (len(rows), 3) or not np.isfinite(scores).all():
        raise ValueError("Unexpected or non-finite NLI logits")
    # Published class order: contradiction, entailment, neutral.
    centered = scores - scores.mean(axis=1, keepdims=True)
    features = np.column_stack((centered, [r["score"] for r in rows]))
    for row, logit in zip(rows, scores):
        row["nli_support"] = bool(np.argmax(logit) == 1)
    return features


def support_labels(rows):
    return np.array([r["label"] == "SUPPORT" for r in rows], dtype=int)


def choose_threshold(probabilities, correct, target=TARGET_PRECISION, minimum=MIN_DECISIONS):
    """Maximize number of decisions subject to calibration precision and sample size."""
    probabilities = np.asarray(probabilities)
    correct = np.asarray(correct, dtype=bool)
    candidates = sorted(set(float(x) for x in probabilities if x > 0.5))
    for threshold in candidates:
        selected = probabilities >= threshold
        n = int(selected.sum())
        if n >= minimum and float(correct[selected].mean()) >= target:
            return threshold
    return None  # never issue this verdict when calibration cannot justify it


def decisions(probabilities, positive, negative):
    probabilities = np.asarray(probabilities)
    result = np.full(len(probabilities), -1, dtype=int)  # review
    if positive is not None:
        result[probabilities >= positive] = 1
    if negative is not None:
        result[(1.0 - probabilities) >= negative] = 0
    return result


def selective_report(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    answered = pred != -1
    def div(a, b):
        return float(a / b) if b else None
    report = {
        "pairs": len(y),
        "coverage": div(answered.sum(), len(y)),
        "decisions": int(answered.sum()),
        "abstained": int((~answered).sum()),
        "selective_accuracy": div(((pred == y) & answered).sum(), answered.sum()),
        "false_unsupported": int(((pred == 0) & (y == 1)).sum()),
        "false_supported": int(((pred == 1) & (y == 0)).sum()),
    }
    for label, value in (("support", 1), ("unsupported", 0)):
        selected = pred == value
        true = y == value
        tp = (selected & true).sum()
        report[label] = {
            "decisions": int(selected.sum()),
            "correct": int(tp),
            "precision": div(tp, selected.sum()),
            # Abstentions remain in the recall denominator.
            "recall": div(tp, true.sum()),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--excluded-dev", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    docs = {d["doc_id"]: d for d in read_jsonl(args.corpus)}
    prior_dev = read_jsonl(args.excluded_dev)
    excluded = {d for c in prior_dev for d in c["cited_doc_ids"]}
    excluded_claims = {c["id"] for c in prior_dev}
    train = read_jsonl(args.train)
    retained = [
        c for c in train if c["id"] not in excluded_claims
        and not (set(c["cited_doc_ids"]) & excluded)
    ]
    samples = examples_from_records(retained, docs)
    parts = partition(samples)
    for part in parts:
        if len(part) < 30 or len(set(support_labels(part))) != 2:
            raise ValueError("Split is too small or lacks both labels")

    import torch
    from sentence_transformers import CrossEncoder
    from sklearn.linear_model import LogisticRegression
    torch.set_num_threads(2)
    embedder = get_embedder("minilm")
    model = CrossEncoder(MODEL, device="cpu", max_length=512)
    ranked = rank_candidates([r for p in parts for r in p], docs, embedder)
    X = score_nli(ranked, docs, model)
    y = support_labels(ranked)
    a = len(parts[0])
    b = a + len(parts[1])
    fit = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
    fit.fit(X[:a], y[:a])
    p_cal = fit.predict_proba(X[a:b])[:, 1]
    p_test = fit.predict_proba(X[b:])[:, 1]
    support_cutoff = choose_threshold(p_cal, y[a:b] == 1)
    unsupported_cutoff = choose_threshold(1.0 - p_cal, y[a:b] == 0)
    cal_pred = decisions(p_cal, support_cutoff, unsupported_cutoff)
    test_pred = decisions(p_test, support_cutoff, unsupported_cutoff)
    test_rows = ranked[b:]

    report = {
        "seed": SEED,
        "model": MODEL,
        "target_calibration_precision": TARGET_PRECISION,
        "minimum_calibration_decisions": MIN_DECISIONS,
        "excluded_train_claims": len(train) - len(retained),
        "splits": {
            name: {
                "pairs": len(part),
                "claims": len({r["claim_id"] for r in part}),
                "documents": len({r["doc_id"] for r in part}),
                "labels": dict(Counter(r["label"] for r in part)),
            }
            for name, part in zip(("fit", "calibration", "test"), parts)
        },
        "thresholds": {"support": support_cutoff, "unsupported": unsupported_cutoff},
        "calibration": selective_report(y[a:b], cal_pred),
        "test": {
            "uncalibrated_minilm": metric(test_rows, "guard_support"),
            "uncalibrated_nli": metric(test_rows, "nli_support"),
            "logistic_no_abstention": selective_report(y[b:], (p_test >= 0.5).astype(int)),
            "selective": selective_report(y[b:], test_pred),
        },
        "inputs_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (args.corpus, args.train, args.excluded_dev)
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    membership = {
        name: [{"claim_id": r["claim_id"], "doc_id": r["doc_id"]} for r in part]
        for name, part in zip(("fit", "calibration", "test"), parts)
    }
    args.output.with_suffix(".split.json").write_text(json.dumps(membership, indent=2) + "\n")
    predictions = [
        {"claim_id": row["claim_id"], "doc_id": row["doc_id"], "label": row["label"],
         "probability_support": float(probability), "decision": int(pred)}
        for row, probability, pred in zip(test_rows, p_test, test_pred)
    ]
    args.output.with_suffix(".pairs.json").write_text(json.dumps(predictions, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
