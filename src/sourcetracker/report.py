"""Turn an index into a portable, offline citation report."""

from collections import Counter
from html import escape
from urllib.parse import urlsplit

from .graph import SupportGraph, citation_loops
from .link import citation_edges
from .review import review_citations
from .store import EXTERNAL, MATCHED, SELF, UNMATCHED, Index

_LABELS = {
    UNMATCHED: "Needs review",
    EXTERNAL: "Source not included",
    MATCHED: "Candidate match",
    SELF: "Self-citation",
}

_STYLE = """
* {box-sizing:border-box}
body {font:16px/1.55 system-ui,sans-serif;color:#202b37;background:#f6f7f9;margin:0}
main {max-width:1000px;margin:auto;padding:32px 20px 64px}
h1,h2,h3 {line-height:1.25;margin:0 0 12px}
h1 {font-size:32px} h2 {font-size:22px} h3 {font-size:17px}
p {margin:8px 0 12px} a {color:#17588c;overflow-wrap:anywhere}
nav {display:flex;flex-wrap:wrap;gap:16px;margin:18px 0}
section {background:white;border:1px solid #dce1e7;border-radius:8px;padding:22px;margin:16px 0}
.metrics {display:grid;grid-template-columns:repeat(auto-fit,minmax(135px,1fr));gap:12px}
.metric {padding:12px;background:#edf1f5;border-radius:5px}
.metric strong {display:block;font-size:25px}
small,.muted {color:#526172}
details {border-top:1px solid #dce1e7;padding:12px 0}
summary {cursor:pointer;overflow-wrap:anywhere}
blockquote {margin:8px 0 12px;padding:8px 14px;border-left:3px solid #a5b6c8;background:#f4f6f8;white-space:pre-wrap;overflow-wrap:anywhere}
.flag {font-weight:650;color:#88440b}
table {width:100%;border-collapse:collapse}
th,td {text-align:left;padding:9px 8px;border-bottom:1px solid #e3e7ea;overflow-wrap:anywhere}
td:first-child {max-width:360px}
ul {padding-left:22px}
@media(max-width:500px){section{padding:14px} main{padding:20px 12px} th,td{padding:6px 3px}}
@media print{body{background:white} main{padding:0} section{break-inside:auto} nav{display:none}}
"""


def _e(value: object) -> str:
    return escape(str(value), quote=True)


def _source(label: str, url: str | None = None) -> str:
    if url:
        try:
            parsed = urlsplit(url)
            if parsed.scheme.lower() in ("http", "https") and parsed.netloc:
                return f'<a href="{_e(url)}" rel="noreferrer">{_e(label)}</a>'
        except ValueError:
            pass
    return _e(label)


def _section(identifier: str, title: str, content: str) -> str:
    return f'<section id="{identifier}"><h2>{_e(title)}</h2>{content}</section>'


def render_report(index: Index) -> str:
    """Render all citations, prioritizing those needing human review."""
    articles = {a.id: a for a in index.articles()}
    claims = {c.id: c for c in index.claims()}
    citations = index.citations()
    counts = Counter(c.status for c in citations)
    graph = SupportGraph.from_index(index)
    held = graph.holding()
    unsupported = [claims[i] for i in sorted(graph.conclusions - held)]
    review = review_citations(index, status="all", top_k=1, limit=max(1, len(citations)))
    metrics = [
        ("Documents", len(articles)), ("Citations", len(citations)),
        ("Need review", counts[UNMATCHED]), ("Outside corpus", counts[EXTERNAL]),
        ("Conclusions without support", len(unsupported)),
    ]
    out = ['<!doctype html><html lang="en"><head><meta charset="utf-8">'
           '<meta name="viewport" content="width=device-width,initial-scale=1">'
           '<title>SourceTracker report</title><style>' + _STYLE + '</style></head><body><main>',
           '<header><h1>SourceTracker report</h1><p>Review citations, find the passages '
           'they point to, and see which conclusions depend on shared sources.</p>'
           '<p class="muted">These are automated screening results, not fact checks. '
           'A candidate match is not proof of support. Sources outside the corpus '
           'are unverified and treated as assumed support in dependency estimates.</p></header>']
    if index.meta("embedder") == "hashing":
        out.append('<p class="muted">Offline word matching is in use. It may miss paraphrases. '
                   'For semantic matching, run with the MiniLM embedder.</p>')
    out.append('<div class="metrics">' + ''.join(
        f'<div class="metric"><strong>{value}</strong>{_e(label)}</div>'
        for label, value in metrics) + '</div>')
    out.append('<nav aria-label="Report sections"><a href="#citations">Citations</a>'
               '<a href="#dependencies">Dependencies</a><a href="#repetition">Possible repetition</a>'
               '<a href="#documents">Documents</a></nav>')
    rows = []
    order = (UNMATCHED, EXTERNAL, MATCHED, SELF)
    for status in order:
        items = [item for item in review["citations"] if item["stored_status"] == status]
        if not items:
            continue
        rows.append(f'<h3>{_e(_LABELS[status])} ({len(items)})</h3>')
        for item in items:
            article = articles[item["article"]]
            target = _source(item["target_title"] or item["target"], item["target_url"] or item["target"])
            opened = " open" if status == UNMATCHED else ""
            rows.append(f'<details{opened}><summary>{_e(article.title)} → { _e(item["target_title"] or item["target"])}</summary>'
                        f'<p><strong>Claim</strong></p><blockquote>{_e(item["claim"])}</blockquote>'
                        f'<p><strong>Cited source:</strong> {target}</p>')
            if item["candidates"]:
                candidate = item["candidates"][0]
                rows.append(f'<p><strong>Closest indexed passage</strong> '
                            f'<small>Similarity: {candidate["similarity"]:.2f}</small></p>'
                            f'<blockquote>{_e(candidate["passage"])}</blockquote>')
                if candidate["numerical_disagreement"]:
                    rows.append('<p class="flag">Possible numerical disagreement. Check the quantities in context.</p>')
            elif status == EXTERNAL:
                rows.append('<p>Include a local copy of this source in the input folder to check its text.</p>')
            else:
                rows.append('<p>No candidate passage available.</p>')
            rows.append('</details>')
    out.append(_section("citations", "Citation review", ''.join(rows) or
                        '<p>No citations detected. Check the supported citation formats.</p>'))
    dependency = ['<p>Estimates are based on the indexed citation graph, including assumed external support.</p>']
    if unsupported:
        dependency.append('<h3>Conclusions without modeled support</h3><ul>' + ''.join(
            f'<li>{_e(articles[c.article_id].title)}: {_e(c.text)}</li>' for c in unsupported) + '</ul>')
    affected = {risk: items for risk, items in graph.source_impacts() if items or risk.claims_lost}
    risks = sorted(affected, key=lambda risk: risk.sort_key())
    if risks:
        dependency.append('<h3>What if a source is removed?</h3>'
                          '<table><thead><tr><th>Source</th><th>Conclusions lose support</th>'
                          '<th>Weakened</th><th>All affected claims*</th></tr></thead><tbody>')
        for risk in risks:
            a = articles.get(risk.source)
            label = _source(a.title, a.url) if a else _source(risk.source, risk.source)
            dependency.append(f'<tr><td>{label}</td><td>{risk.lost}</td>'
                              f'<td>{risk.weakened}</td><td>{risk.claims_lost}</td></tr>')
        dependency.append('</tbody></table><p class="muted">*All sentences losing modeled support, including conclusions.</p>')
        for risk in risks:
            if not affected[risk]:
                continue
            title = articles[risk.source].title if risk.source in articles else risk.source
            dependency.append(f'<details><summary>View affected conclusions: {_e(title)}</summary><ul>')
            for c in affected[risk]:
                claim = claims[c.claim_id]
                path = ' → '.join(articles[claims[i].article_id].title for i in c.path)
                dependency.append(f'<li><strong>{_e(c.status.capitalize())}:</strong> {_e(claim.text)} '
                                  f'({c.supports_before} → {c.supports_after} supports)'
                                  f'<br><small>{_e(path)} → {_e(title)}</small></li>')
            dependency.append('</ul></details>')
    else:
        dependency.append('<p>No source removal changed the modeled support.</p>')
    loops = citation_loops(citation_edges(list(claims.values()), citations))
    if loops:
        dependency.append('<h3>Citation loops</h3><ul>' + ''.join(
            '<li>' + _e(' ↔ '.join(loop)) + '</li>' for loop in loops) + '</ul>')
    out.append(_section("dependencies", "Source dependencies", ''.join(dependency)))
    passages = {p.id: p for p in index.passages()}
    repeats = index.similar_links()
    repetition = ['<p>Similar wording without an identified citation path. '
                  'These are not evidence of plagiarism and are never counted as support.</p>']
    for link in repeats:
        c, p = claims[link.claim_id], passages[link.passage_id]
        repetition.append(f'<details><summary>{_e(articles[c.article_id].title)} resembles '
                          f'{_e(articles[p.article_id].title)}</summary><blockquote>{_e(c.text)}</blockquote>'
                          f'<blockquote>{_e(p.text)}</blockquote></details>')
    if not repeats:
        repetition.append('<p>No possible repetition detected.</p>')
    out.append(_section("repetition", "Possible repetition", ''.join(repetition)))
    docs = '<ul>' + ''.join(
        f'<li>{_source(a.title, a.url)} <small>({_e(a.id)})</small></li>' for a in articles.values()
    ) + '</ul>'
    out.append(_section("documents", "Indexed documents", docs +
                        f'<p class="muted">Embedding method: {_e(index.meta("embedder"))}. '
                        'This report contains excerpts from the input documents; review before sharing.</p>'))
    out.append('</main></body></html>')
    return '\n'.join(out)
