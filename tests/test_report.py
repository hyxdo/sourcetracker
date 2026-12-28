from pathlib import Path

from sourcetracker.cli import main


def corpus_at(tmp_path):
    corpus = tmp_path / "articles"
    corpus.mkdir()
    (corpus / "survey.md").write_text(
        "---\nid: survey\ntitle: Reef survey\n---\n"
        "Urchin density rose from four to eleven animals per square meter.\n",
        encoding="utf-8",
    )
    (corpus / "brief.md").write_text(
        "---\nid: brief\ntitle: Policy & review\n---\n"
        "Urchin density rose from four to eleven animals per square meter [@survey].\n\n"
        "The reef has a new protected area [missing report](https://example.org/report).\n",
        encoding="utf-8",
    )
    return corpus


def test_check_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    corpus = corpus_at(tmp_path)
    assert main(["check", str(corpus)]) == 0
    output = tmp_path / "sourcetracker-report.html"
    html = output.read_text(encoding="utf-8")
    assert "Citation review" in html
    assert "Policy &amp; review" in html
    assert "Candidate match (1)" in html
    assert "Source not included (1)" in html
    assert 'example.org/report' in html
    assert "Closest indexed passage" in html
    assert "eleven animals" in html
    assert "Embedding method: hashing" in html
    assert "Source dependencies" in html
    assert not (tmp_path / "sourcetracker.db").exists()
    assert main(["check", str(corpus)]) == 2
    assert output.read_text(encoding="utf-8") == html
    assert main(["check", str(corpus), "--force"]) == 0


def test_check_rejects_output_inside_corpus(tmp_path):
    corpus = corpus_at(tmp_path)
    output = corpus / "report.html"
    assert main(["check", str(corpus), "-o", str(output)]) == 2
    assert not output.exists()


def test_report_escapes_untrusted_fields():
    from sourcetracker.report import _source, _e
    assert "<script>" not in _e("<script>")
    assert "<a " not in _source("Bad", "javascript:alert(1)")
    assert "&quot;" in _source("Good", 'https://example.org/?q="x"')


def test_report_evaluates_each_removed_source_once(make_index, monkeypatch):
    from sourcetracker.graph import SupportGraph
    from sourcetracker.report import render_report

    index = make_index({
        "survey": "Fish counts rose in the northern bay.",
        "brief": "Fish counts rose in the northern bay [@survey]. "
                 "Therefore fish counts in the northern bay merit monitoring.",
    })
    removals = []
    holding = SupportGraph.holding

    def counted(self, removed=frozenset()):
        if removed:
            removals.append(set(removed))
        return holding(self, removed)

    monkeypatch.setattr(SupportGraph, "holding", counted)
    html = render_report(index)
    assert removals == [{"survey"}]
    assert "View affected conclusions" in html
    assert "Therefore fish counts" in html
