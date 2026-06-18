# 📚 RepoRAG — Code-Aware Research Assistant

A Retrieval-Augmented Generation (RAG) system that ingests AI/ML research papers
and answers natural-language questions with **citation-backed** responses. Ask a
question, RepoRAG retrieves the most relevant passages from your papers and an
LLM answers using only that context — citing the source file and page for every
claim.

Built to demonstrate the full RAG pipeline end-to-end:
**chunking → embedding → vector retrieval → grounded generation.**

---

## ✨ Features

- **PDF ingestion** with per-page text extraction (PyMuPDF).
- **Semantic chunking** sized to the embedder's real token limit (no silent truncation).
- **Local vector store** (ChromaDB, cosine similarity) — no external DB needed.
- **Grounded answers with citations** via the Hugging Face Inference Providers API.
- **Graceful degradation** — if no LLM token is set, it falls back to showing the
  top retrieved passages, so the demo always works.
- **Streamlit UI** with live retrieval-latency readout, expandable source passages,
  and in-app PDF upload + re-indexing.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A[PDF papers] --> B[Extract text per page<br/>PyMuPDF]
    B --> C[Chunk<br/>~900 chars, 150 overlap]
    C --> D[Embed<br/>all-MiniLM-L6-v2]
    D --> E[(ChromaDB<br/>cosine)]

    Q[User question] --> F[Embed query]
    F --> E
    E --> G[Top-k chunks<br/>+ source + page]
    G --> H[Prompt with context]
    H --> I[LLM via HF<br/>Inference Providers]
    I --> J[Cited answer]
```

Plain-text view of the same flow:

```
INGEST (offline):  PDFs -> page text -> chunks -> embeddings -> ChromaDB
QUERY  (online):   question -> embed -> top-k search -> prompt -> LLM -> cited answer
```

---

## 📂 Project structure

```
repo-rag/
├── data/
│   └── papers/          # drop your PDFs here
├── src/
│   ├── config.py        # paths, model names, chunk/retrieval params
│   ├── ingest.py        # PDF -> chunks -> embeddings -> ChromaDB
│   ├── retrieve.py      # query -> top-k chunks (+ metadata)
│   ├── generate.py      # chunks + query -> cited LLM answer
│   └── app.py           # Streamlit UI
├── chroma_db/           # persistent vector store (auto-created)
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🚀 Run locally

```bash
# 1. Clone and enter the project
git clone https://github.com/HeliGitGenius/repo-rag.git
cd repo-rag

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add a token (free read token from https://huggingface.co/settings/tokens)
cp .env.example .env             # then edit .env and paste your token
export HF_TOKEN=hf_xxx           # or: set it however your shell/OS prefers

# 5. Add 5-10 PDFs to data/papers/, then build the index
python src/ingest.py

# 6. Launch the app
streamlit run src/app.py
```

> **No token?** The app still runs in **retrieval-only mode** — it shows the most
> relevant passages instead of an LLM-written answer. Useful for testing the
> retrieval half without using any API quota.

### Command-line sanity checks (optional)

```bash
python src/retrieve.py "What loss function is used for detection?"
python src/generate.py "Summarize the main contribution of these papers."
```

---

## ⚙️ Configuration

All knobs live in `src/config.py` and can be overridden by environment variables:

| Setting        | Default                              | Notes                                   |
|----------------|--------------------------------------|-----------------------------------------|
| Embedding model| `all-MiniLM-L6-v2`                   | 256-token cap — chunks sized to fit     |
| LLM            | `mistralai/Mistral-7B-Instruct-v0.3` | override with `HF_MODEL` env var         |
| Chunk size     | 900 chars (~220 tokens)              | + 150-char overlap                       |
| Top-k          | 5                                    | adjustable from the UI slider            |

If the default LLM is gated or unavailable on your free quota, try
`Qwen/Qwen2.5-7B-Instruct` or `HuggingFaceH4/zephyr-7b-beta`:

```bash
export HF_MODEL=Qwen/Qwen2.5-7B-Instruct
```

---

## ☁️ Deploy to Hugging Face Spaces (free)

1. Create a new **Space** → SDK: **Streamlit**.
2. Push this repo to the Space (or connect your GitHub repo).
3. In the Space's own `README.md`, add this front matter at the very top so it
   knows where the app lives:

   ```yaml
   ---
   title: RepoRAG
   emoji: 📚
   colorFrom: blue
   colorTo: indigo
   sdk: streamlit
   app_file: src/app.py
   pinned: false
   ---
   ```

4. Add your token under **Settings → Variables and secrets** as `HF_TOKEN`.
5. **Ship the index with the repo** so the Space doesn't have to re-ingest on
   every restart: comment out `chroma_db/` in `.gitignore`, run
   `python src/ingest.py` locally, and commit the `chroma_db/` folder.
   (Alternatively, upload PDFs and click *Build index* from the sidebar once the
   Space is live.)

---

## 🖼️ Screenshot

> _Add a screenshot of the running app here, e.g._ `docs/screenshot.png`
>
> ![RepoRAG UI](docs/screenshot.png)

---

## 📝 Resume bullet

> Built **RepoRAG**, a RAG research assistant (ChromaDB + `all-MiniLM-L6-v2`
> embeddings + Hugging Face Inference Providers) enabling natural-language
> querying over 10+ ML papers with citation-backed answers and sub-2s retrieval;
> deployed on Hugging Face Spaces with a Streamlit UI.

---

## 🧰 Tech stack

Python · Streamlit · ChromaDB · sentence-transformers · PyMuPDF ·
langchain-text-splitters · Hugging Face `huggingface_hub` (Inference Providers)
