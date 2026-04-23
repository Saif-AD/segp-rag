"""
Shared pytest fixtures for RAG figure-data test suites.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from sentence_transformers import SentenceTransformer

from helpers import (
    MODEL_NAME,
    EVAL_SET_PATH,
    SECTIONS_JSONL,
    build_chunks,
    build_faiss_index,
)


@pytest.fixture(scope="session")
def embedding_model():
    return SentenceTransformer(MODEL_NAME)


@pytest.fixture(scope="session")
def eval_items():
    items = []
    with EVAL_SET_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


@pytest.fixture(scope="session")
def answerable_items(eval_items):
    return [it for it in eval_items if not it.get("unanswerable", False)]


@pytest.fixture(scope="session")
def default_index_and_meta(embedding_model):
    """Build chunks with default params (350, 50) and return (index, meta)."""
    chunks = build_chunks(SECTIONS_JSONL, 350, 50)
    index, meta = build_faiss_index(chunks, embedding_model)
    return index, meta
