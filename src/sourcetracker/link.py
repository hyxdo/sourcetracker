"""Connect claims to the passages they rely on and to text that resembles them."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass

import numpy as np

from .embed import Thresholds
from .graph import reachable
from .numeric import numerical_disagreement
from .parse import url_key
from .store import EXTERNAL, MATCHED, SELF, UNMATCHED, ArticleRow, CitationRow, ClaimRow, Index

MIN_REPETITION_WORDS = 6  # shorter sentences resemble each other by chance
MAX_REPETITIONS_PER_CLAIM = 5


@dataclass(frozen=True)
class Match:
    passage_id: int
    score: float
    evidence_claim_id: int  # the sentence in the passage closest to the claim


class PassageMatcher:
    """Rank the passages of an article against a claim."""

    def __init__(self, index: Index) -> None:
        passage_ids, self._passages = index.passage_vectors()
        claim_ids, self._claims = index.claim_vectors()
        self._passage_position = {p: i for i, p in enumerate(passage_ids)}
        self._claim_position = {c: i for i, c in enumerate(claim_ids)}
        self._article_passages: dict[str, list[int]] = defaultdict(list)
        for passage in index.passages():
            self._article_passages[passage.article_id].append(passage.id)
        self._passage_claims: dict[int, list[int]] = defaultdict(list)
        self.claims = index.claims()
        for claim in self.claims:
            self._passage_claims[claim.passage_id].append(claim.id)

    def claim_vector(self, claim_id: int) -> np.ndarray:
        return self._claims[self._claim_position[claim_id]]

    def repetition_scores(
        self, positions: list[int], threshold: float
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Score queries in blocks without allocating a claims-by-claims matrix."""
        for start in range(0, len(positions), 64):
            block = positions[start:start + 64]
            scores = self._claims[block] @ self._claims.T
            for i, row in zip(block, scores):
                # Matrix multiplication can round differently near the cutoff.
                if np.any(np.abs(row - threshold) < 1e-5):
                    row = self._claims @ self._claims[i]
                yield i, row

    def rank(self, vector: np.ndarray, article_id: str) -> list[Match]:
        """Return the article's passages, best first.

        A passage scores as high as its best sentence, because one matching
        sentence can be diluted when the whole passage is embedded together.
        """
        matches = []
        for passage_id in self._article_passages.get(article_id, []):
            claim_ids = self._passage_claims[passage_id]
            sentence_scores = self._claims[[self._claim_position[c] for c in claim_ids]] @ vector
            best = int(np.argmax(sentence_scores))
            passage_score = float(self._passages[self._passage_position[passage_id]] @ vector)
            score = max(passage_score, float(sentence_scores[best]))
            matches.append(Match(passage_id, score, claim_ids[best]))
        matches.sort(key=lambda m: (-m.score, m.passage_id))
        return matches


def resolve_targets(articles: list[ArticleRow]) -> dict[str, str]:
    """Map every way of naming an article to its id."""
    names = {}
    for article in articles:
        names[article.id] = article.id
        if article.url:
            names[url_key(article.url)] = article.id
    return names


def citation_edges(claims: list[ClaimRow], citations: list[CitationRow]) -> dict[str, set[str]]:
    """Build the article-level citation graph from resolved citations."""
    article_of = {claim.id: claim.article_id for claim in claims}
    edges: dict[str, set[str]] = defaultdict(set)
    for citation in citations:
        if citation.target_article_id and citation.status != SELF:
            edges[article_of[citation.claim_id]].add(citation.target_article_id)
    return dict(edges)


def _link_citations(index: Index, matcher: PassageMatcher, threshold: float) -> None:
    names = resolve_targets(index.articles())
    claims = {claim.id: claim for claim in matcher.claims}
    for citation in index.citations():
        target_article = names.get(citation.target)
        if target_article is None:
            index.resolve_citation(citation.id, None, EXTERNAL)
        elif target_article == claims[citation.claim_id].article_id:
            index.resolve_citation(citation.id, target_article, SELF)
        else:
            ranked = matcher.rank(matcher.claim_vector(citation.claim_id), target_article)
            best = ranked[0] if ranked else None
            if (
                best is not None
                and best.score >= threshold
                and not numerical_disagreement(
                    claims[citation.claim_id].text, claims[best.evidence_claim_id].text
                )
            ):
                index.resolve_citation(
                    citation.id, target_article, MATCHED, best.passage_id,
                    best.evidence_claim_id, best.score,
                )
            else:
                score = best.score if best else None
                index.resolve_citation(citation.id, target_article, UNMATCHED, score=score)


def _explained_by_citations(
    a: ClaimRow, b: ClaimRow, reach: Mapping[int, set[str]]
) -> bool:
    """Tell whether a citation path accounts for two claims saying the same thing."""
    reach_a = reach.get(a.id, set())
    reach_b = reach.get(b.id, set())
    return b.article_id in reach_a or a.article_id in reach_b or bool(reach_a & reach_b)


_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _published_before(a: str | None, b: str | None) -> bool:
    """Tell whether date a is known to come before date b."""
    first = _ISO_DATE.match(a or "")
    second = _ISO_DATE.match(b or "")
    return bool(first and second) and first.group() < second.group()


def _link_repetition(index: Index, matcher: PassageMatcher, threshold: float) -> None:
    """Record text that resembles a claim where no citation path explains it."""
    claims = matcher.claims
    published = {article.id: article.published for article in index.articles()}
    if not claims or len(published) < 2:
        return  # Only cross-article pairs can count as repetition.
    citations = index.citations()
    edges = citation_edges(claims, citations)
    cited: dict[int, set[str]] = defaultdict(set)
    for citation in citations:
        if citation.target_article_id and citation.status != SELF:
            cited[citation.claim_id].add(citation.target_article_id)
    reach = {claim_id: reachable(edges, targets) for claim_id, targets in cited.items()}

    # A claim that names a source it really matches is already attributed.
    attributed = {c.claim_id for c in citations if c.status in (MATCHED, EXTERNAL)}
    eligible = np.array([len(c.text.split()) >= MIN_REPETITION_WORDS for c in claims])
    queries = [i for i, c in enumerate(claims) if eligible[i] and c.id not in attributed]
    for i, scores in matcher.repetition_scores(queries, threshold):
        claim = claims[i]
        hits: list[tuple[ClaimRow, float]] = []
        for j in np.flatnonzero((scores >= threshold) & eligible):
            other = claims[int(j)]
            if other.article_id == claim.article_id:
                continue
            # An article can't repeat something that was published after it.
            if _published_before(published[claim.article_id], published[other.article_id]):
                continue
            if _explained_by_citations(claim, other, reach):
                continue
            hits.append((other, float(scores[j])))

        # If the claim resembles both a source and an article relaying that
        # source, only the source is worth reporting.
        found = {other.article_id for other, _ in hits}
        best_by_passage: dict[int, float] = {}
        for other, score in hits:
            if (reach.get(other.id, set()) - {other.article_id}) & found:
                continue
            if score > best_by_passage.get(other.passage_id, -1.0):
                best_by_passage[other.passage_id] = score
        ranked = sorted(best_by_passage.items(), key=lambda item: (-item[1], item[0]))
        for passage_id, score in ranked[:MAX_REPETITIONS_PER_CLAIM]:
            index.add_similar_link(claim.id, passage_id, score)


def _link_premises(index: Index, matcher: PassageMatcher, threshold: float) -> None:
    """Tie each conclusion to the earlier cited claims that bear on it."""
    claims = matcher.claims
    citing = {c.claim_id for c in index.citations() if c.status != SELF}
    by_article: dict[str, list[ClaimRow]] = defaultdict(list)
    for claim in claims:
        by_article[claim.article_id].append(claim)
    for claim in claims:
        if not claim.is_conclusion:
            continue
        for earlier in by_article[claim.article_id]:
            if earlier.ord >= claim.ord or earlier.id not in citing:
                continue
            score = float(matcher.claim_vector(claim.id) @ matcher.claim_vector(earlier.id))
            if score >= threshold:
                index.add_premise(claim.id, earlier.id, score)


def link_index(index: Index, thresholds: Thresholds) -> None:
    matcher = PassageMatcher(index)
    _link_citations(index, matcher, thresholds.match)
    _link_repetition(index, matcher, thresholds.similar)
    _link_premises(index, matcher, thresholds.premise)
