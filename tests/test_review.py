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
