"""
retrieve.py
===========
Query-time retrieval for RepoRAG.

A `Retriever` holds the embedding model + Chroma collection so they are loaded
ONCE and reused across many queries (important for the Streamlit app, which
caches a single instance). Calling `retrieve()` embeds the query and returns
the top-k most similar chunks with their metadata.

Quick manual test:

    python src/retrieve.py "What loss function is used for object detection?"
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

import chromadb
from sentence_transformers import SentenceTransformer

from config import CHROMA_DIR, COLLECTION_NAME, EMBED_MODEL_NAME, TOP_K


@dataclass
class RetrievedChunk:
    """One retrieved passage plus where it came from."""

    text: str
    source: str
    page: int
    score: float  # cosine similarity in [0, 1]; higher = more relevant


class Retriever:
    """Loads the model + vector store and answers similarity queries."""

    def __init__(self) -> None:
        self.model = SentenceTransformer(EMBED_MODEL_NAME)
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        # get_collection raises if the index hasn't been built yet — surface a
        # clear error instead of a confusing stack trace.
        try:
            self.collection = client.get_collection(COLLECTION_NAME)
        except Exception as exc:
            raise RuntimeError(
                f"Collection '{COLLECTION_NAME}' not found. "
                f"Run `python src/ingest.py` first. ({exc})"
            ) from exc

    def count(self) -> int:
        """How many chunks are in the store (handy for the UI/header)."""
        return self.collection.count()

    def retrieve(self, query: str, top_k: int = TOP_K) -> list[RetrievedChunk]:
        """Return the top_k chunks most similar to `query`."""
        if not query.strip():
            return []

        query_vec = self.model.encode(
            [query], normalize_embeddings=True
        ).tolist()

        results = self.collection.query(
            query_embeddings=query_vec,
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        # Chroma returns one list per query; we sent a single query -> index 0.
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        dists = results["distances"][0]

        chunks: list[RetrievedChunk] = []
        for doc, meta, dist in zip(docs, metas, dists):
            # With cosine space Chroma returns distance = 1 - similarity.
            similarity = 1.0 - float(dist)
            chunks.append(
                RetrievedChunk(
                    text=doc,
                    source=str(meta.get("source", "unknown")),
                    page=int(meta.get("page", -1)),
                    score=round(similarity, 4),
                )
            )
        return chunks


if __name__ == "__main__":
    user_query = " ".join(sys.argv[1:]) or "Summarize the main contribution."
    retriever = Retriever()
    print(f"Index holds {retriever.count()} chunks.\n")
    for i, chunk in enumerate(retriever.retrieve(user_query), start=1):
        print(f"[{i}] {chunk.source} (p.{chunk.page})  score={chunk.score}")
        preview = chunk.text[:220].replace("\n", " ")
        print(f"    {preview}...\n")
