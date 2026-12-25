from sourcetracker.evidence import METHODS, select_bundle


def test_bundles_are_bounded_and_keep_source_order():
    sentences = ["first finding", "second finding", "other context", "third finding"]
    scores = [0.9, 0.7, 0.1, 0.8]
    assert select_bundle("finding", sentences, scores, size=2, method="semantic") == [0, 3]
    for method in METHODS:
        result = select_bundle("finding", sentences, scores, size=2, method=method)
        assert len(result) == 2
        assert result == sorted(set(result))
        assert select_bundle("finding", sentences, scores, size=10, method=method) == list(range(4))
        assert select_bundle("finding", [], [], method=method) == []
    result = select_bundle("finding", sentences, scores, size=2, method="contiguous")
    assert result[1] - result[0] == 1


def test_lexical_overlap_breaks_semantic_tie():
    assert select_bundle("metal strength", ["water temperature", "metal strength"], [0.4, 0.4], size=1) == [1]


def test_review_bundle_is_optional_and_in_source_order(make_index):
    from sourcetracker.review import review_citations

    index = make_index({
        "study": "The cable was made of copper.\n\nThe cable was 100 meters long.\n\nA separate experiment measured rainfall.",
        "report": "The copper cable was 100 meters long [@study].",
    })
    plain = review_citations(index, status="all")
    assert "evidence_bundle" not in plain["citations"][0]
    result = review_citations(index, status="all", bundle_size=2, bundle_method="contiguous")
    sentences = result["citations"][0]["evidence_bundle"]
    assert len(sentences) == 2
    assert sentences[0]["sentence"] == "The cable was made of copper."
    assert sentences[1]["sentence"] == "The cable was 100 meters long."
    assert result["citations"][0]["stored_status"] == plain["citations"][0]["stored_status"]
