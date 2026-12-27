"""Import explicitly requested public HTTPS pages without following their links."""

from __future__ import annotations

import http.client
import ipaddress
import socket
import ssl
from html import escape
from urllib.parse import urljoin, urlsplit, urlunsplit

MAX_PAGE_BYTES = 1_500_000
MAX_REDIRECTS = 4
TIMEOUT = 10


def _target(url: str) -> tuple[str, str]:
    if any(ord(c) < 32 or ord(c) == 127 for c in url):
        raise ValueError("URL contains control characters.")
    parts = urlsplit(url)
    if (parts.scheme != "https" or not parts.hostname or parts.username is not None
            or parts.password is not None or parts.port not in (None, 443)):
        raise ValueError("Use a public HTTPS URL with no credentials or custom port.")
    host = parts.hostname.encode("idna").decode("ascii")
    path = urlunsplit(("", "", parts.path or "/", parts.query, ""))
    return host, path


def _public_address(host: str) -> str:
    # Resolve once, reject non-public/mixed answers, then connect to the checked IP.
    answers = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    addresses = [ipaddress.ip_address(answer[4][0]) for answer in answers]
    if not addresses or any(
        not ip.is_global or ip.is_multicast or ip.is_reserved or
        getattr(ip, "is_site_local", False) for ip in addresses
    ):
        raise ValueError("The address is not a public web server.")
    return str(addresses[0])


class _PinnedHTTPS(http.client.HTTPSConnection):
    def __init__(self, host: str, address: str):
        super().__init__(host, timeout=TIMEOUT, context=ssl.create_default_context())
        self.address = address

    def connect(self):
        raw = socket.create_connection((self.address, 443), self.timeout)
        try:
            # Validate the certificate against the original hostname, not the IP.
            self.sock = self._context.wrap_socket(raw, server_hostname=self.host)
        except BaseException:
            raw.close()
            raise


def fetch_html(url: str) -> bytes:
    """Return bounded UTF-8 HTML, tagged with its final URL for citation matching."""
    current = url.strip()
    for hop in range(MAX_REDIRECTS + 1):
        host, path = _target(current)
        connection = _PinnedHTTPS(host, _public_address(host))
        try:
            connection.request("GET", path, headers={
                "User-Agent": "SourceTracker/0.1 (document citation review)",
                "Accept": "text/html,application/xhtml+xml",
                "Accept-Encoding": "identity",
            })
            response = connection.getresponse()
            if response.status in (301, 302, 303, 307, 308):
                location = response.getheader("Location")
                if not location or hop == MAX_REDIRECTS:
                    raise ValueError("Too many redirects or missing redirect location.")
                current = urljoin(current, location)
                continue
            if response.status != 200:
                raise ValueError(f"Website returned HTTP {response.status}.")
            if response.headers.get_content_type() not in ("text/html", "application/xhtml+xml"):
                raise ValueError("The URL did not return an HTML document.")
            if response.getheader("Content-Encoding", "identity").lower() != "identity":
                raise ValueError("The website returned unsupported compressed content.")
            data = response.read(MAX_PAGE_BYTES + 1)
            if len(data) > MAX_PAGE_BYTES:
                raise ValueError("Web page exceeds the 1.5 MB limit.")
            charset = response.headers.get_content_charset() or "utf-8"
            try:
                text = data.decode(charset, errors="replace")
            except LookupError:
                text = data.decode("utf-8", errors="replace")
            # The parser reads metadata, not scripts or external resources.
            prefix = f'<meta name="sourcetracker:retrieved-url" content="{escape(current, quote=True)}">'
            return (prefix + text).encode("utf-8")
        finally:
            connection.close()
    raise ValueError("Too many redirects.")
