"""
generate.py
===========
Generation step for RepoRAG.

Takes the chunks returned by retrieve.py, builds a grounded prompt, and asks an
LLM (served through the Hugging Face Inference Providers API) to answer using
ONLY that context, with citations.

API note: HF deprecated the old `requests.post` to api-inference.huggingface.co.
The current path is the OpenAI-compatible router, accessed via
`InferenceClient(...).chat.completions.create(...)`.

Quick manual test (needs HF_TOKEN set):

    python src/generate.py "What datasets were used for evaluation?"
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

from huggingface_hub import InferenceClient

from config import HF_TOKEN, LLM_MODEL_NAME, MAX_NEW_TOKENS, SEED, TOP_K
from retrieve import RetrievedChunk, Retriever

SYSTEM_PROMPT = (
    "You are a precise research assistant. Answer the user's question using "
    "ONLY the provided context. If the context does not contain the answer, "
    "say so plainly — do not invent facts. Cite every claim with the bracketed "
    "source number and its filename + page, e.g. [1] (paper.pdf, p.3)."
)


@dataclass
class RAGResult:
    """Bundles everything the UI needs to render one answer."""

    answer: str
    chunks: list[RetrievedChunk]
    used_llm: bool  # False => we fell back to retrieval-only (no/failed LLM)


def build_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks into a numbered, citable context block."""
    blocks = []
    for i, c in enumerate(chunks, start=1):
        blocks.append(f"[{i}] (Source: {c.source}, page {c.page})\n{c.text}")
    return "\n\n".join(blocks)


def build_prompt(query: str, context: str) -> str:
    """The user-turn content: context first, then the question."""
    return (
        f"Context:\n{context}\n\n"
        f"Question: {query}\n\n"
        "Answer (with citations):"
    )


def _retrieval_only_answer(chunks: list[RetrievedChunk]) -> str:
    """Fallback shown when no LLM is available so the demo still works."""
    if not chunks:
        return "No relevant passages were found in the indexed papers."
    lines = ["**LLM unavailable — showing the most relevant passages instead:**\n"]
    for i, c in enumerate(chunks, start=1):
        preview = c.text.strip().replace("\n", " ")
        lines.append(f"[{i}] *{c.source}, p.{c.page}* — {preview[:300]}...")
    return "\n\n".join(lines)


def generate_answer(query: str, chunks: list[RetrievedChunk]) -> RAGResult:
    """Generate a cited answer from the retrieved chunks.

    Degrades gracefully: if there is no HF token or the API call fails, we
    return the retrieved passages so the pipeline is still demonstrable.
    """
    if not chunks:
        return RAGResult(
            answer="No relevant passages were found in the indexed papers.",
            chunks=[],
            used_llm=False,
        )

    if not HF_TOKEN:
        return RAGResult(
            answer=_retrieval_only_answer(chunks),
            chunks=chunks,
            used_llm=False,
        )

    context = build_context(chunks)
    prompt = build_prompt(query, context)

    try:
        client = InferenceClient(token=HF_TOKEN)
        completion = client.chat.completions.create(
            model=LLM_MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            max_tokens=MAX_NEW_TOKENS,
            temperature=0.2,  # low temp -> faithful, less hallucination
            seed=SEED,
        )
        answer = completion.choices[0].message.content.strip()
        return RAGResult(answer=answer, chunks=chunks, used_llm=True)
    except Exception as exc:  # network / quota / gated-model / etc.
        fallback = _retrieval_only_answer(chunks)
        fallback += f"\n\n_(LLM call failed: {exc})_"
        return RAGResult(answer=fallback, chunks=chunks, used_llm=False)


def answer_query(query: str, top_k: int = TOP_K) -> RAGResult:
    """End-to-end convenience: retrieve then generate. Used by the CLI."""
    retriever = Retriever()
    chunks = retriever.retrieve(query, top_k=top_k)
    return generate_answer(query, chunks)


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "What is the main contribution of these papers?"
    result = answer_query(q)
    print("=" * 70)
    print(result.answer)
    print("=" * 70)
    print(f"(used_llm={result.used_llm}, model={LLM_MODEL_NAME})")
