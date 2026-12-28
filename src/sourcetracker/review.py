"""Inspect stored citation decisions alongside their ranked candidate evidence."""
from __future__ import annotations

from collections import defaultdict

from .evidence import METHODS, select_bundle
from .link import Match, PassageMatcher
from .numeric import numerical_disagreement
from .store import EXTERNAL, MATCHED, SELF, UNMATCHED, Index

REVIEW_STATUSES = ("needs-review", MATCHED, UNMATCHED, EXTERNAL, SELF, "all")


def review_citations(
    index: Index,
    *,
    article_id: str | None = None,
    status: str = "needs-review",
    top_k: int = 3,
    limit: int = 50,
    bundle_size: int = 0,
    bundle_method: str = "hybrid",
) -> dict:
    """Read-only review queue. Scores are similarity, not certainty of support."""
    if status not in REVIEW_STATUSES or top_k <= 0 or limit <= 0:
        raise ValueError("Choose a valid status and positive top-k and limit.")
    if bundle_size < 0 or bundle_method not in METHODS:
        raise ValueError("Choose a nonnegative evidence bundle size and valid method.")
    articles = {a.id: a for a in index.articles()}
    if article_id is not None and article_id not in articles:
        raise ValueError(f"Unknown article {article_id!r}.")
    claims = {c.id: c for c in index.claims()}
    passages = {p.id: p for p in index.passages()}
    by_article = defaultdict(list)
    if bundle_size:
        for source_claim in claims.values():
            by_article[source_claim.article_id].append(source_claim)
        for rows in by_article.values():
            rows.sort(key=lambda c: (c.ord, c.id))
    chosen = [
        c for c in index.citations()
        if (article_id is None or claims[c.claim_id].article_id == article_id)
        and (
            status == "all"
            or (status == "needs-review" and c.status in (UNMATCHED, EXTERNAL))
            or c.status == status
        )
    ]
    matcher = None
    results = []
    for citation in chosen[:limit]:
        claim = claims[citation.claim_id]
        target = articles.get(citation.target_article_id)
        candidates = []
        bundle = []
        if target is not None and citation.status != SELF:
            # A matched citation already stores the winning passage and sentence.
            if (
                top_k == 1 and not bundle_size and citation.status == MATCHED
                and citation.passage_id is not None and citation.evidence_claim_id is not None
                and citation.score is not None
            ):
                ranked = [Match(citation.passage_id, citation.score, citation.evidence_claim_id)]
            else:
                if matcher is None:
                    matcher = PassageMatcher(index)
                ranked = matcher.rank(matcher.claim_vector(claim.id), target.id)
            for match in ranked[:top_k]:
                passage = passages[match.passage_id]
                evidence = claims[match.evidence_claim_id].text
                candidates.append({
                    "passage_id": passage.id,
                    "section": passage.section,
                    "passage": passage.text,
                    "best_sentence": evidence,
                    "similarity": match.score,
                    "numerical_disagreement": numerical_disagreement(claim.text, evidence),
                    "selected_at_build": citation.passage_id == passage.id,
                })
            if bundle_size:
                source_rows = by_article[target.id]
                vector = matcher.claim_vector(claim.id)
                scores = [float(matcher.claim_vector(c.id) @ vector) for c in source_rows]
                sentences = [c.text for c in source_rows]
                offsets = select_bundle(claim.text, sentences, scores, size=bundle_size, method=bundle_method)
                bundle = [{"claim_id": source_rows[i].id, "passage_id": source_rows[i].passage_id,
                           "sentence": sentences[i], "similarity": scores[i]} for i in offsets]
        results.append({
            "citation_id": citation.id,
            "article": claim.article_id,
            "claim": claim.text,
            "target": citation.target_article_id or citation.target,
            "target_title": target.title if target else None,
            "target_url": target.url if target else None,
            "stored_status": citation.status,
            "stored_score": citation.score,
            "candidates": candidates,
            **({"evidence_bundle": bundle, "bundle_method": bundle_method} if bundle_size else {}),
        })
    return {
        "total": len(chosen),
        "returned": len(results),
        "status_filter": status,
        "citations": results,
    }

