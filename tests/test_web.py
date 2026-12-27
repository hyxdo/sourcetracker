from email.message import Message
from pathlib import Path
import pytest

from sourcetracker import web
from sourcetracker.parse import parse_html
from sourcetracker.documents import check_documents


class Response:
    def __init__(self, status, body=b"", location=None):
        self.status = status
        self.body = body
        self.headers = Message()
        self.headers["Content-Type"] = "text/html; charset=utf-8"
        if location:
            self.headers["Location"] = location

    def getheader(self, name, default=None):
        return self.headers.get(name, default)

    def read(self, limit):
        return self.body[:limit]


def test_import_matches_relative_citation(monkeypatch):
    pages = iter([
        Response(200, b'<article><p>Fish increased by 10 percent <a href="/survey">according to the survey</a>.</p></article>'),
        Response(200, b'<article><p>Fish increased by 10 percent.</p></article>'),
    ])
    class Connection:
        def __init__(self, host, address):
            assert host == "example.org"
            assert address == "93.184.216.34"
        def request(self, *args, **kwargs): pass
        def getresponse(self): return next(pages)
        def close(self): pass
    monkeypatch.setattr(web, "_PinnedHTTPS", Connection)
    monkeypatch.setattr(web, "_public_address", lambda host: "93.184.216.34")
    a = web.fetch_html("https://example.org/article")
    b = web.fetch_html("https://example.org/survey")
    parsed = parse_html(a.decode(), Path("a.html"))
    assert parsed.url == "https://example.org/article"
    assert parsed.sentences[0].citations[0].target == "example.org/survey"
    assert "Candidate match (1)" in check_documents([("a.html", a), ("b.html", b)])


@pytest.mark.parametrize("url", ["http://example.org", "https://user:pass@example.org",
                                "https://example.org:8080", "file:///etc/passwd"])
def test_reject_bad_url(url):
    with pytest.raises(ValueError):
        web.fetch_html(url)


def test_private_dns_rejected(monkeypatch):
    monkeypatch.setattr(web.socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("127.0.0.1", 443))])
    with pytest.raises(ValueError, match="not a public"):
        web._public_address("localhost")


def test_redirect_is_revalidated(monkeypatch):
    class Connection:
        def __init__(self, *args): pass
        def request(self, *args, **kwargs): pass
        def getresponse(self): return Response(302, location="http://127.0.0.1/private")
        def close(self): pass
    monkeypatch.setattr(web, "_PinnedHTTPS", Connection)
    monkeypatch.setattr(web, "_public_address", lambda host: "93.184.216.34")
    with pytest.raises(ValueError, match="HTTPS"):
        web.fetch_html("https://example.org")
