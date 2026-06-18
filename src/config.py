"""
config.py
=========
Single source of truth for paths, model names, and tunable parameters.

Keeping these here (instead of scattered across files) makes the project
easy to reconfigure and easy to read in a code review / interview.
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# Project root = the folder that contains both `src/` and `data/`.
ROOT_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = ROOT_DIR / "data" / "papers"      # put your PDFs here
CHROMA_DIR: Path = ROOT_DIR / "chroma_db"          # persistent vector store

COLLECTION_NAME: str = "research_papers"

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
# Embedding model. all-MiniLM-L6-v2 is small (~80 MB), fast, and good enough
# for semantic search. IMPORTANT: its max input is 256 tokens — anything
# longer is silently truncated. We size our chunks below to respect that.
EMBED_MODEL_NAME: str = "all-MiniLM-L6-v2"
EMBED_MAX_TOKENS: int = 256

# LLM served via the Hugging Face Inference Providers API (OpenAI-compatible).
# Override with the HF_MODEL env var without touching code.
#
# NOTE: this MUST be a chat/instruct model that providers serve via the
# chat-completions endpoint. mistralai/Mistral-7B-Instruct-v0.3 currently gets
# routed to a text-generation-only backend on the free tier and returns
# "not a chat model", so the default is Qwen2.5-7B-Instruct instead.
# Other reliable alternatives:
#   - "meta-llama/Llama-3.1-8B-Instruct" (may require accepting the license)
#   - "Qwen/Qwen2.5-Coder-7B-Instruct"   (extra-good for code questions)
LLM_MODEL_NAME: str = os.getenv("HF_MODEL", "Qwen/Qwen2.5-7B-Instruct")

# HF token. HF's own convention is HF_TOKEN; we also accept HF_API_KEY because
# the project brief used that name. HF_TOKEN wins if both are set.
HF_TOKEN: str | None = os.getenv("HF_TOKEN") or os.getenv("HF_API_KEY")

# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
# Sizes are in CHARACTERS (the splitter counts characters). ~900 chars is
# roughly 200-230 tokens for English prose — comfortably under the 256-token
# embedder cap, so the whole chunk actually gets embedded.
CHUNK_SIZE: int = 900
CHUNK_OVERLAP: int = 150

# ---------------------------------------------------------------------------
# Retrieval / generation
# ---------------------------------------------------------------------------
TOP_K: int = 5            # number of chunks to retrieve per query
MAX_NEW_TOKENS: int = 512  # cap on the LLM's answer length
SEED: int = 42            # reproducibility
