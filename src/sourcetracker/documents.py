"""Check a small collection of documents without writing input files or an index."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from .build import index_articles
from .embed import get_embedder
from .parse import parse_article, validate_articles
from .report import render_report
from .store import Index

MAX_FILES = 30
MAX_BYTES = 3_000_000
MAX_SENTENCES = 2_000


@contextmanager
def index_documents(
    files: Sequence[tuple[str, bytes]], embedder: str = "hashing"
) -> Iterator[Index]:
    """Open an in-memory index of (filename, UTF-8 bytes) pairs until context exit."""
    if not files or len(files) > MAX_FILES:
        raise ValueError(f"Select between 1 and {MAX_FILES} documents.")
    if sum(len(data) for _, data in files) > MAX_BYTES:
        raise ValueError("Choose documents totaling at most 3 MB.")

    names = set()
    articles = []
    sentence_count = 0
    # Match load_corpus ordering regardless of upload order.
    for name, data in sorted(files, key=lambda item: item[0]):
        if not name or "/" in name or "\\" in name or "\x00" in name or name in (".", ".."):
            raise ValueError("Use plain filenames, not directory paths.")
        if name.casefold() in names:
            raise ValueError(f"Duplicate filename: {name}")
        names.add(name.casefold())
        if not data.strip():
            raise ValueError(f"Empty document: {name}")
        raw = data.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
        article = parse_article(raw, Path(name))
        sentence_count += sum(len(p.sentences) for p in article.passages)
        if sentence_count > MAX_SENTENCES:
            raise ValueError(f"Select a smaller collection (at most {MAX_SENTENCES} sentences).")
        articles.append(article)
    if not sentence_count:
        raise ValueError("No readable sentences found.")
    validate_articles(articles)

    encoder = get_embedder(embedder)
    with Index.create(":memory:") as index:
        index_articles(index, articles, encoder, encoder.thresholds)
        yield index


def check_documents(files: Sequence[tuple[str, bytes]], embedder: str = "hashing") -> str:
    """Return a standalone HTML report for the supplied documents."""
    with index_documents(files, embedder) as index:
        return render_report(index)
