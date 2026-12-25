"""Select a bounded, ordered bundle of candidate evidence sentences."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

METHODS = ("semantic", "hybrid", "contiguous")


def _terms(text: str) -> list[str]:
    return re.findall(r"[\w]+", text.casefold())


def lexical_scores(query: str, sentences: Sequence[str]) -> list[float]:
    """BM25 over the sentences of one known source, not the entire corpus."""
    words = set(_terms(query))
    terms = [Counter(_terms(sentence)) for sentence in sentences]
    lengths = [sum(count.values()) for count in terms]
    if not terms:
        return []
    average = sum(lengths) / len(terms) or 1.0
    idf = {
        word: math.log(1.0 + (len(terms) - df + 0.5) / (df + 0.5))
        for word in sorted(words)
        for df in (sum(word in count for count in terms),)
    }
    output = []
    for count, length in zip(terms, lengths):
        norm = 1.2 * (0.25 + 0.75 * length / average)
        output.append(sum(
            weight * (count[word] * 2.2) / (count[word] + norm)
            for word, weight in idf.items() if count[word]
        ))
    return output


def select_bundle(
    query: str,
    sentences: Sequence[str],
    semantic_scores: Sequence[float],
    *,
    size: int = 3,
    method: str = "hybrid",
) -> list[int]:
    """Return sentence offsets in source order; never use evidence labels.

    Hybrid uses equally weighted reciprocal rank fusion. Contiguous uses the
    highest-scoring fixed-width window according to the same fused scores.
    Scores tied at the same value share a rank, including lexical zero ties.
    """
    if method not in METHODS or size <= 0:
        raise ValueError("Choose a valid evidence method and positive bundle size.")
    if len(sentences) != len(semantic_scores):
        raise ValueError("Sentence and similarity counts must agree.")
    if not len(sentences):
        return []
    values = [float(score) for score in semantic_scores]
    if not all(math.isfinite(score) for score in values):
        raise ValueError("Similarity scores must be finite.")
    size = min(size, len(sentences))
    if method == "semantic":
        return sorted(sorted(range(len(sentences)), key=lambda i: (-values[i], i))[:size])

    def reciprocal_ranks(scores):
        rank = 0
        previous = None
        result = [0.0] * len(scores)
        for position, i in enumerate(sorted(range(len(scores)), key=lambda i: (-scores[i], i)), 1):
            if scores[i] != previous:
                rank = position
                previous = scores[i]
            result[i] = 1.0 / (10 + rank)
        return result

    # No lexical overlap is not evidence that any one sentence is more relevant.
    lexical = lexical_scores(query, sentences)
    fused = [a + b for a, b in zip(reciprocal_ranks(values), reciprocal_ranks(lexical))]
    if method == "hybrid":
        return sorted(sorted(range(len(sentences)), key=lambda i: (-fused[i], i))[:size])
    start = max(range(len(sentences) - size + 1), key=lambda i: (sum(fused[i:i + size]), -i))
    return list(range(start, start + size))
