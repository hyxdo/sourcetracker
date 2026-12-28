from sourcetracker.review import review_citations


def test_review_exposes_numeric_conflict_and_external_citation(make_index):
    index = make_index({
        "study": "The experiment used 100 meters of cable.",
        "report": (
            "The experiment used 200 meters of cable [@study].\n\n"
            "The experiment used 100 meters of cable [@study].\n\n"
            "A separate finding needs confirmation [source](https://example.org/study)."
        ),
    })
    result = review_citations(index, article_id="report")
    assert result["total"] == 2
    by_status = {row["stored_status"]: row for row in result["citations"]}
    candidate = by_status["unmatched"]["candidates"][0]
    assert candidate["numerical_disagreement"]
    assert "100 meters" in candidate["passage"]
    assert not candidate["selected_at_build"]
    assert by_status["external"]["candidates"] == []
    matched = review_citations(index, status="matched")["citations"][0]
    assert matched["candidates"][0]["selected_at_build"]
    assert not matched["candidates"][0]["numerical_disagreement"]
    assert review_citations(index, limit=1)["total"] == 2
    assert review_citations(index, limit=1)["returned"] == 1


def test_top_match_reuses_stored_evidence_without_loading_vectors(make_index, monkeypatch):
    index = make_index({
        "survey": "Many fish returned to the bay. Fish counts rose by 10 percent.\n\nRainfall declined.",
        "brief": "Fish counts rose by 10 percent [@survey].",
    })
    ranked = review_citations(index, status="matched", top_k=2)["citations"][0]
    assert len(ranked["candidates"]) == 2

    def unexpected():
        raise AssertionError("top match should already be stored")

    monkeypatch.setattr(index, "claim_vectors", unexpected)
    monkeypatch.setattr(index, "passage_vectors", unexpected)
    result = review_citations(index, status="all", top_k=1)
    assert result["citations"][0]["candidates"] == ranked["candidates"][:1]


def test_single_candidate_still_ranks_unmatched_and_builds_bundles(make_index):
    index = make_index({
        "survey": "Fish counts rose by 10 percent.",
        "brief": "Fish counts rose by 10 percent [@survey]. Fish counts rose by 30 percent [@survey].",
    })
    items = review_citations(index, status="all", top_k=1, bundle_size=1)["citations"]
    assert [item["stored_status"] for item in items] == ["matched", "unmatched"]
    assert all(len(item["evidence_bundle"]) == 1 for item in items)
    assert items[1]["candidates"][0]["numerical_disagreement"]
