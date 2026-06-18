"""
app.py
======
Streamlit UI for RepoRAG: Code-Aware Research Assistant.

Run locally:
    streamlit run src/app.py

The visual theme treats the project like a code editor (the subject is code +
research papers): a Tokyo-Night-style palette, JetBrains Mono for data/labels,
"syntax-highlighted" source citations, and one signature animated element (the
title + ambient aurora). All the styling lives in THEME_CSS below; the app
logic is unchanged from the plain version.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import HF_TOKEN, LLM_MODEL_NAME, TOP_K  # noqa: E402
from generate import generate_answer  # noqa: E402
from retrieve import Retriever  # noqa: E402

st.set_page_config(page_title="RepoRAG", page_icon="⬡", layout="wide")


# ===========================================================================
# THEME
# ===========================================================================
THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;700&display=swap');

:root {
  --bg:      #0d0e1c;
  --bg2:     #14162e;
  --surface: rgba(28, 30, 58, 0.55);
  --border:  rgba(125, 249, 255, 0.16);
  --cyan:    #7df9ff;
  --violet:  #bb9af7;
  --pink:    #ff7eb6;
  --amber:   #ffcb6b;
  --green:   #9ece6a;
  --text:    #c8d3f5;
  --muted:   #6b75a0;
  --mono: 'JetBrains Mono', ui-monospace, monospace;
  --display: 'Space Grotesk', sans-serif;
  --body: 'Inter', sans-serif;
}

/* ---- app background + ambient aurora ---------------------------------- */
.stApp {
  background:
    radial-gradient(40rem 30rem at 78% -10%, rgba(187,154,247,0.18), transparent 60%),
    radial-gradient(46rem 34rem at -8% 8%, rgba(125,249,255,0.16), transparent 55%),
    var(--bg);
  color: var(--text);
  font-family: var(--body);
}
.stApp::before {
  content: ""; position: fixed; inset: -20%; z-index: 0; pointer-events: none;
  background:
    radial-gradient(30rem 24rem at 20% 80%, rgba(255,126,182,0.12), transparent 60%),
    radial-gradient(28rem 22rem at 90% 70%, rgba(125,249,255,0.10), transparent 60%);
  animation: drift 22s ease-in-out infinite alternate;
}
@keyframes drift { from { transform: translate3d(-2%, 0, 0); } to { transform: translate3d(3%, -3%, 0); } }

[data-testid="stHeader"] { background: transparent; }
.block-container { position: relative; z-index: 1; padding-top: 2.4rem; max-width: 1100px; }

/* ---- hero -------------------------------------------------------------- */
.rr-eyebrow {
  font-family: var(--mono); font-size: 0.78rem; letter-spacing: 0.18em;
  text-transform: uppercase; color: var(--cyan); opacity: 0.85; margin-bottom: 0.35rem;
}
.rr-title {
  font-family: var(--display); font-weight: 700; font-size: 3.4rem; line-height: 1;
  margin: 0 0 0.5rem; letter-spacing: -0.02em;
  background: linear-gradient(100deg, var(--cyan), var(--violet) 45%, var(--pink) 80%, var(--cyan));
  background-size: 280% 100%;
  -webkit-background-clip: text; background-clip: text;
  -webkit-text-fill-color: transparent;
  animation: sweep 9s linear infinite;
}
@keyframes sweep { to { background-position: 280% 0; } }
.rr-sub { font-size: 1.02rem; color: var(--muted); margin: 0 0 0.4rem; max-width: 46rem; }

/* ---- section labels ---------------------------------------------------- */
.rr-label {
  font-family: var(--mono); font-size: 0.82rem; letter-spacing: 0.1em;
  text-transform: uppercase; color: var(--violet); margin: 1.4rem 0 0.4rem;
}
.rr-label::before { content: "▌ "; color: var(--cyan); }

/* ---- text input -------------------------------------------------------- */
.stTextInput input {
  background: var(--bg2) !important; color: var(--text) !important;
  border: 1px solid var(--border) !important; border-radius: 12px !important;
  font-family: var(--mono) !important; font-size: 0.98rem !important;
  padding: 0.85rem 1rem !important;
}
.stTextInput input:focus {
  border-color: var(--cyan) !important;
  box-shadow: 0 0 0 3px rgba(125,249,255,0.18) !important;
}
.stTextInput input::placeholder { color: var(--muted) !important; }

/* ---- metrics as terminal readouts ------------------------------------- */
[data-testid="stMetric"] {
  background: var(--surface); border: 1px solid var(--border);
  border-radius: 14px; padding: 1rem 1.2rem;
  backdrop-filter: blur(8px);
}
[data-testid="stMetricLabel"] {
  font-family: var(--mono) !important; text-transform: uppercase;
  letter-spacing: 0.1em; color: var(--muted) !important; font-size: 0.72rem !important;
}
[data-testid="stMetricValue"] {
  font-family: var(--mono) !important; color: var(--cyan) !important;
  text-shadow: 0 0 22px rgba(125,249,255,0.45);
}
[data-testid="stMetricDelta"] { font-family: var(--mono) !important; }

/* ---- answer panel (bordered container) -------------------------------- */
[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--surface); border: 1px solid var(--border) !important;
  border-left: 3px solid var(--cyan) !important; border-radius: 12px;
  box-shadow: 0 0 40px rgba(125,249,255,0.07);
}

/* ---- expanders as file cards ------------------------------------------ */
[data-testid="stExpander"] details {
  background: var(--bg2); border: 1px solid var(--border) !important;
  border-radius: 12px !important; margin-bottom: 0.5rem;
}
[data-testid="stExpander"] summary { font-family: var(--mono) !important; font-size: 0.85rem; }
[data-testid="stExpander"] summary:hover { color: var(--cyan) !important; }

/* ---- buttons ----------------------------------------------------------- */
.stButton > button {
  font-family: var(--mono) !important; font-weight: 700 !important;
  border: 1px solid var(--cyan) !important; border-radius: 10px !important;
  color: var(--bg) !important;
  background: linear-gradient(100deg, var(--cyan), var(--violet)) !important;
  transition: transform 0.12s ease, box-shadow 0.12s ease !important;
}
.stButton > button:hover {
  transform: translateY(-1px);
  box-shadow: 0 8px 26px rgba(125,249,255,0.3) !important;
}

/* ---- sidebar ----------------------------------------------------------- */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, rgba(20,22,46,0.95), rgba(13,14,28,0.95));
  border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] * { color: var(--text); }
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { font-family: var(--display) !important; }

/* ---- alerts (retrieval-only warning) ---------------------------------- */
[data-testid="stAlert"] {
  background: rgba(255,203,107,0.10) !important; border-radius: 12px !important;
  border: 1px solid rgba(255,203,107,0.4) !important;
}

/* ---- syntax-highlighted citations ------------------------------------- */
.rr-cite { font-family: var(--mono); font-size: 0.92rem; }
.rr-cite .src { color: var(--cyan); }
.rr-cite .pg  { color: var(--amber); }

h1, h2, h3 { font-family: var(--display); }

@media (prefers-reduced-motion: reduce) {
  .stApp::before, .rr-title { animation: none !important; }
}
</style>
"""


def inject_theme() -> None:
    st.markdown(THEME_CSS, unsafe_allow_html=True)


def hero() -> None:
    st.markdown(
        """
        <div class="rr-eyebrow">// retrieval-augmented generation</div>
        <div class="rr-title">RepoRAG</div>
        <p class="rr-sub">Ask across your AI/ML papers. Every answer is grounded in
        retrieved passages and cited to its source file and page.</p>
        """,
        unsafe_allow_html=True,
    )


# ===========================================================================
# Cached resources
# ===========================================================================
@st.cache_resource(show_spinner="Loading embedding model and vector store...")
def load_retriever() -> Retriever | None:
    try:
        return Retriever()
    except Exception:
        return None


def rebuild_index(reset: bool = True) -> int:
    from ingest import build_index

    n = build_index(reset=reset)
    load_retriever.clear()
    return n


# ===========================================================================
# Sidebar
# ===========================================================================
def sidebar() -> None:
    st.sidebar.markdown('<div class="rr-label">index status</div>', unsafe_allow_html=True)

    retriever = load_retriever()
    if retriever is None:
        st.sidebar.warning("No index found. Add PDFs below, then build it.")
    else:
        st.sidebar.success(f"Index ready · {retriever.count()} chunks")

    st.sidebar.caption(f"model · {LLM_MODEL_NAME}")
    st.sidebar.caption("token · detected" if HF_TOKEN else "token · none (retrieval-only)")

    st.sidebar.markdown('<div class="rr-label">add papers</div>', unsafe_allow_html=True)
    from config import DATA_DIR

    uploads = st.sidebar.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)
    if uploads:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        for f in uploads:
            (DATA_DIR / f.name).write_bytes(f.getbuffer())
        st.sidebar.info(f"Saved {len(uploads)} file(s) to data/papers/.")

    if st.sidebar.button("Build / rebuild index"):
        with st.spinner("Ingesting PDFs into the vector store..."):
            n = rebuild_index(reset=True)
        if n:
            st.sidebar.success(f"Indexed {n} chunks.")
        else:
            st.sidebar.error("No PDFs found in data/papers/.")
        st.rerun()


# ===========================================================================
# Main
# ===========================================================================
def main() -> None:
    inject_theme()
    hero()
    sidebar()

    retriever = load_retriever()

    st.markdown('<div class="rr-label">query</div>', unsafe_allow_html=True)
    query = st.text_input(
        "query", label_visibility="collapsed",
        placeholder="How does YOLO handle small-object detection?",
    )
    top_k = st.slider("Passages to retrieve (top-k)", 3, 10, TOP_K)

    if not query:
        st.caption("Type a question above to run the pipeline.")
        return

    if retriever is None:
        st.error("No index yet. Use the sidebar to add PDFs and build the index.")
        return

    with st.status("Running pipeline...", expanded=False) as status:
        status.update(label="Retrieving relevant passages...")
        t0 = time.perf_counter()
        chunks = retriever.retrieve(query, top_k=top_k)
        retrieval_ms = (time.perf_counter() - t0) * 1000

        status.update(label="Generating grounded answer...")
        result = generate_answer(query, chunks)
        status.update(label="Done", state="complete")

    c1, c2 = st.columns(2)
    c1.metric("Retrieval latency", f"{retrieval_ms:.0f} ms",
              delta="under 2s target" if retrieval_ms < 2000 else "over target")
    c2.metric("Passages used", str(len(result.chunks)))

    st.markdown('<div class="rr-label">answer</div>', unsafe_allow_html=True)
    if not result.used_llm:
        st.warning("Retrieval-only mode — no LLM answer generated.")
    with st.container(border=True):
        st.markdown(result.answer)

    st.markdown('<div class="rr-label">retrieved passages</div>', unsafe_allow_html=True)
    for i, c in enumerate(result.chunks, start=1):
        header = f"[{i}]  {c.source} · page {c.page} · sim {c.score}"
        with st.expander(header):
            st.markdown(
                f'<div class="rr-cite"><span class="src">{c.source}</span> '
                f'· <span class="pg">page {c.page}</span></div>',
                unsafe_allow_html=True,
            )
            st.write(c.text)


if __name__ == "__main__":
    main()
