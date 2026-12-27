import sqlite3

import pytest

from sourcetracker.build import build_index
from sourcetracker.documents import check_documents, index_documents
from sourcetracker.report import render_report
from sourcetracker.review import review_citations
from sourcetracker.store import Index


def test_upload_report():
    html = check_documents([
        ("source.md", b"Fish populations rose by 10 percent."),
        ("article.md", b"Fish populations rose by 10 percent [@source]."),
    ])
    assert "Candidate match (1)" in html
    assert "Fish populations rose" in html


@pytest.mark.parametrize("files", [
    [],
    [("../source.md", b"Text.")],
    [("foo.pdf", b"Text.")],
    [("foo.md", b"  ")],
    [("a.md", b"Text."), ("A.md", b"Text.")],
    [("huge.md", b"x" * 3_000_001)],
    [("long.md", b"One sentence. " * 2001)],
    [("x.md", b"Alpha."), ("x.html", b"<p>Bravo.</p>")],
    [("bad.md", b"\xff")],
    [("bad\x00.md", b"Text.")],
])
def test_reject_invalid_uploads(files):
    with pytest.raises(ValueError):
        check_documents(files)


def test_app_renders():
    pytest.importorskip("streamlit")
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    import sourcetracker
    app = AppTest.from_file(str(Path(sourcetracker.__file__).with_name("app.py")))
    app.run()
    assert not app.exception
    assert app.title[0].value == "SourceTracker"


def test_memory_index_matches_directory_report(tmp_path, embedder):
    files = [
        ("z.md", b"\xef\xbb\xbf# Brief\r\n\r\nFish populations rose by 10 percent [@a]."),
        ("a.html", b"<main><p>Fish populations rose by 10 percent.</p></main>"),
    ]
    corpus = tmp_path / "docs"
    corpus.mkdir()
    for name, data in files:
        (corpus / name).write_bytes(data)
    database = tmp_path / "articles.db"
    build_index(corpus, database, embedder)
    with Index.open(database) as stored, index_documents(files) as memory:
        assert memory.connection.execute("PRAGMA database_list").fetchone()[2] == ""
        assert render_report(memory) == render_report(stored)
        assert review_citations(memory, status="all") == review_citations(stored, status="all")
        assert [a.path for a in memory.articles()] == ["a.html", "z.md"]
    with pytest.raises(sqlite3.ProgrammingError):
        memory.articles()


def test_upload_parsed_once_per_file(monkeypatch):
    from sourcetracker import parse

    parsed = []
    original = parse.parse_markdown

    def counted(raw, path):
        parsed.append(path.name)
        return original(raw, path)

    monkeypatch.setattr(parse, "parse_markdown", counted)
    check_documents([("b.md", b"One article."), ("a.md", b"Another article.")])
    assert parsed == ["a.md", "b.md"]
