"""Inspect stored citation decisions alongside their ranked candidate evidence."""
from __future__ import annotations

from .link import PassageMatcher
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
) -> dict:
    """Read-only review queue. Scores are similarity, not certainty of support."""
    if status not in REVIEW_STATUSES or top_k <= 0 or limit <= 0:
        raise ValueError("Choose a valid status and positive top-k and limit.")
    articles = {a.id: a for a in index.articles()}
    if article_id is not None and article_id not in articles:
        raise ValueError(f"Unknown article {article_id!r}.")
    claims = {c.id: c for c in index.claims()}
    passages = {p.id: p for p in index.passages()}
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
        if target is not None and citation.status != SELF:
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
        })
    return {
        "total": len(chosen),
        "returned": len(results),
        "status_filter": status,
        "citations": results,
    }
