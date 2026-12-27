"""Local browser interface. Run with sourcetracker app."""

import streamlit as st
import streamlit.components.v1 as components

from sourcetracker.documents import check_documents
from sourcetracker.embed import EmbedderUnavailable

st.set_page_config(page_title="SourceTracker", layout="wide")
st.title("SourceTracker")
st.write("Check citations in an article and the sources it references.")
st.caption("Choose saved HTML or Markdown files. Files stay on this computer; the report is a screening aid, not a fact check.")

files = st.file_uploader(
    "Article and source documents", type=["md", "markdown", "html", "htm"],
    accept_multiple_files=True, on_change=lambda: st.session_state.pop("report", None),
)
with st.expander("How to prepare documents"):
    st.markdown(
        "Save websites as HTML or use Markdown with source links. "
        "A Markdown claim can cite another file named survey.md using "
        "`[@survey]`. Include the cited documents too, or the report will mark them as missing."
    )
method = st.radio("Matching method", ["Offline word matching", "Semantic matching (MiniLM)"],
                  on_change=lambda: st.session_state.pop("report", None))
st.caption("Offline matching needs no model download. Semantic matching requires the optional embeddings installation.")
if st.button("Check citations", type="primary", disabled=not files):
    st.session_state.pop("report", None)
    try:
        with st.spinner("Checking documents..."):
            st.session_state["report"] = check_documents(
                [(file.name, file.getvalue()) for file in files],
                "hashing" if method.startswith("Offline") else "minilm",
            )
    except (OSError, ValueError, EmbedderUnavailable) as error:
        st.error(str(error))

if "report" in st.session_state:
    report = st.session_state["report"]
    st.download_button("Download HTML report", report, "sourcetracker-report.html", "text/html")
    components.html(report, height=850, scrolling=True)
