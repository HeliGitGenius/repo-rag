"""
ingest.py
=========
Ingest pipeline for RepoRAG.

    PDF files  ->  page text  ->  overlapping chunks  ->  embeddings  ->  ChromaDB

Run it directly to (re)build the vector store from every PDF in data/papers/:

    python src/ingest.py
    python src/ingest.py --reset      # wipe and rebuild from scratch

Each stored chunk carries metadata (source filename, page number, chunk index)
so the retriever and the UI can show citations.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Iterable

import chromadb
import fitz  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

from config import (
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    DATA_DIR,
    EMBED_MODEL_NAME,
    SEED,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger("ingest")


# ---------------------------------------------------------------------------
# PDF -> text
# ---------------------------------------------------------------------------
def extract_pages(pdf_path: Path) -> list[tuple[int, str]]:
    """Return a list of (page_number, page_text) for one PDF.

    Page numbers are 1-indexed to match what a human sees in a PDF viewer.
    Raises on a corrupt/unreadable file so the caller can skip it gracefully.
    """
    pages: list[tuple[int, str]] = []
    with fitz.open(pdf_path) as doc:
        for i, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if text:  # skip blank / image-only pages
                pages.append((i, text))
    return pages


# ---------------------------------------------------------------------------
# text -> chunks
# ---------------------------------------------------------------------------
def make_splitter() -> RecursiveCharacterTextSplitter:
    """Recursive splitter that prefers paragraph/sentence boundaries.

    chunk_size/overlap are in characters (see config.py for why ~900 chars
    keeps us under the embedder's 256-token cap).
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],  # most -> least preferred
    )


def chunk_pdf(pdf_path: Path, splitter: RecursiveCharacterTextSplitter) -> list[dict]:
    """Turn one PDF into a list of chunk records (text + metadata)."""
    records: list[dict] = []
    chunk_index = 0
    for page_number, page_text in extract_pages(pdf_path):
        for piece in splitter.split_text(page_text):
            piece = piece.strip()
            if not piece:
                continue
            records.append(
                {
                    "id": f"{pdf_path.stem}::p{page_number}::c{chunk_index}",
                    "text": piece,
                    "metadata": {
                        "source": pdf_path.name,
                        "page": page_number,
                        "chunk_index": chunk_index,
                    },
                }
            )
            chunk_index += 1
    return records


# ---------------------------------------------------------------------------
# ChromaDB
# ---------------------------------------------------------------------------
def get_collection(reset: bool = False) -> chromadb.api.models.Collection.Collection:
    """Open (or create) the persistent Chroma collection.

    We use cosine similarity, which pairs naturally with normalized
    sentence-transformer embeddings.
    """
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
            logger.info("Deleted existing collection '%s'.", COLLECTION_NAME)
        except Exception:
            pass  # collection didn't exist yet — fine
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def embed_texts(model: SentenceTransformer, texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts. normalize_embeddings=True => cosine-ready."""
    vectors = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    return vectors.tolist()


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def iter_pdfs(folder: Path) -> Iterable[Path]:
    """Yield every .pdf in `folder`, sorted for deterministic ordering."""
    return sorted(folder.glob("*.pdf"))


def build_index(reset: bool = False) -> int:
    """Full pipeline. Returns the number of chunks indexed."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pdfs = list(iter_pdfs(DATA_DIR))
    if not pdfs:
        logger.warning("No PDFs found in %s. Add some and re-run.", DATA_DIR)
        return 0

    logger.info("Loading embedding model '%s'...", EMBED_MODEL_NAME)
    model = SentenceTransformer(EMBED_MODEL_NAME)
    # Encoding is deterministic, but set the seed anyway for reproducibility.
    import numpy as np

    np.random.seed(SEED)

    collection = get_collection(reset=reset)
    splitter = make_splitter()

    total = 0
    for pdf in pdfs:
        try:
            records = chunk_pdf(pdf, splitter)
        except Exception as exc:  # graceful fallback for a bad PDF
            logger.error("Skipping %s — could not parse (%s).", pdf.name, exc)
            continue

        if not records:
            logger.warning("No extractable text in %s — skipping.", pdf.name)
            continue

        embeddings = embed_texts(model, [r["text"] for r in records])
        # upsert => re-running on the same PDF overwrites instead of duplicating
        collection.upsert(
            ids=[r["id"] for r in records],
            embeddings=embeddings,
            documents=[r["text"] for r in records],
            metadatas=[r["metadata"] for r in records],
        )
        logger.info("Indexed %-40s %3d chunks", pdf.name, len(records))
        total += len(records)

    logger.info("Done. %d chunks across %d PDFs. Store: %s", total, len(pdfs), CHROMA_DIR)
    return total


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the RepoRAG vector index.")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete the existing collection before indexing.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_index(reset=args.reset)
