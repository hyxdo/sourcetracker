"""Validate uploaded documents and create an ephemeral report."""

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Sequence

from .build import build_index
from .embed import get_embedder
from .parse import HTML_SUFFIXES, MARKDOWN_SUFFIXES, load_corpus
from .report import render_report
from .store import Index

MAX_FILES = 30
MAX_BYTES = 3_000_000
MAX_SENTENCES = 2_000


def check_documents(files: Sequence[tuple[str, bytes]], embedder: str = "hashing") -> str:
    if not files or len(files) > MAX_FILES:
        raise ValueError(f"Select between 1 and {MAX_FILES} documents.")
    if sum(len(data) for _, data in files) > MAX_BYTES:
        raise ValueError("Choose documents totaling at most 3 MB.")
    names = set()
    with TemporaryDirectory(prefix="sourcetracker-app-") as directory:
        root = Path(directory)
        corpus = root / "documents"
        corpus.mkdir()
        for name, data in files:
            if not name or "/" in name or "\\" in name or name in (".", ".."):
                raise ValueError("Use plain filenames, not directory paths.")
            if Path(name).suffix.lower() not in MARKDOWN_SUFFIXES | HTML_SUFFIXES:
                raise ValueError(f"Unsupported document format: {name}")
            if name.casefold() in names:
                raise ValueError(f"Duplicate filename: {name}")
            names.add(name.casefold())
            if not data.strip():
                raise ValueError(f"Empty document: {name}")
            (corpus / name).write_bytes(data)
        articles = load_corpus(corpus)
        sentence_count = sum(len(p.sentences) for a in articles for p in a.passages)
        if not sentence_count:
            raise ValueError("No readable sentences found.")
        if sentence_count > MAX_SENTENCES:
            raise ValueError(f"Select a smaller collection (at most {MAX_SENTENCES} sentences).")
        database = root / "index.db"
        build_index(corpus, database, get_embedder(embedder))
        with Index.open(database) as index:
            return render_report(index)

