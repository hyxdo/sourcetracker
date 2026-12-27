"""Local browser interface. Run with sourcetracker app."""

import http.client
import streamlit as st
import streamlit.components.v1 as components

from sourcetracker.documents import check_documents
from sourcetracker.embed import EmbedderUnavailable
from sourcetracker.web import fetch_html

st.set_page_config(page_title="SourceTracker", layout="wide")
st.title("SourceTracker")
st.write("Check citations in an article and the sources it references.")
st.caption("Add saved documents or public web pages. The report is a screening aid, not a fact check.")

files = st.file_uploader(
    "Article and source documents", type=["md", "markdown", "html", "htm"],
    accept_multiple_files=True, on_change=lambda: st.session_state.pop("report", None),
)
urls_text = st.text_area(
    "Public HTTPS page URLs (optional, one per line)",
    placeholder="https://example.com/article",
    on_change=lambda: st.session_state.pop("report", None),
)
urls = list(dict.fromkeys(line.strip() for line in urls_text.splitlines() if line.strip()))
st.caption("Only the pages you enter are fetched; linked sources are not fetched automatically.")
with st.expander("How to prepare documents"):
    st.markdown(
        "Save websites as HTML or use Markdown with source links. "
        "A Markdown claim can cite another file named survey.md using "
        "`[@survey]`. Include the cited documents too, or the report will mark them as missing."
    )
method = st.radio("Matching method", ["Offline word matching", "Semantic matching (MiniLM)"],
                  on_change=lambda: st.session_state.pop("report", None))
st.caption("Offline matching needs no model download. Semantic matching requires the optional embeddings installation.")
if st.button("Check citations", type="primary", disabled=not files and not urls):
    st.session_state.pop("report", None)
    try:
        with st.spinner("Checking documents..."):
            if len(urls) > 10:
                raise ValueError("Enter at most 10 page URLs at a time.")
            documents = [(file.name, file.getvalue()) for file in files]
            names = {name.casefold() for name, _ in documents}
            for i, url in enumerate(urls, 1):
                name = f"web-page-{i}.html"
                while name.casefold() in names:
                    name = "_" + name
                names.add(name.casefold())
                try:
                    documents.append((name, fetch_html(url)))
                except (OSError, ValueError, http.client.HTTPException) as error:
                    st.warning(f"Could not import {url}: {error}")
            if not documents:
                raise ValueError("No documents could be imported. Upload saved files instead.")
            st.session_state["report"] = check_documents(
                documents,
                "hashing" if method.startswith("Offline") else "minilm",
            )
    except (OSError, ValueError, EmbedderUnavailable) as error:
        st.error(str(error))

if "report" in st.session_state:
    report = st.session_state["report"]
    st.download_button("Download HTML report", report, "sourcetracker-report.html", "text/html")
    components.html(report, height=850, scrolling=True)

