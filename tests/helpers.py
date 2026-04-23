"""
Shared helpers for RAG figure-data test suites.

Contains chunking, indexing, retrieval, and evaluation functions
used across all figure tests. Imported by test modules directly.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_EVAL_DIR = _PROJECT_ROOT / "eval"
_SRC_DIR = _PROJECT_ROOT / "src"
RESULTS_DIR = Path(__file__).resolve().parent / "results"

sys.path.insert(0, str(_SRC_DIR))
sys.path.insert(0, str(_EVAL_DIR))

from config import DATA_PROCESSED, INDEX_DIR  # noqa: E402
from metrics import (  # noqa: E402
    reciprocal_rank,
    precision_at_k,
    recall_at_k,
    average_precision,
    ndcg_at_k,
    hit_at_k,
    scope_contamination_rate,
    scope_precision,
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L12-v2"
SECTIONS_JSONL = DATA_PROCESSED / "sections.jsonl"
EVAL_SET_PATH = _EVAL_DIR / "eval_set_gold.jsonl"


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def simple_tokenise(text: str) -> List[str]:
    return _TOKEN_RE.findall(text)


def detokenise(tokens: List[str]) -> str:
    out: List[str] = []
    for t in tokens:
        if out and re.match(r"[^\w\s]", t):
            out[-1] = out[-1] + t
        else:
            out.append(t)
    return " ".join(out).strip()


def make_chunks_iter(
    tokens: List[str], chunk_size: int, overlap: int
) -> Iterator[List[str]]:
    start = 0
    n = len(tokens)
    while start < n:
        end = min(start + chunk_size, n)
        yield tokens[start:end]
        if end == n:
            break
        start = end - overlap


def build_chunks(sections_path: Path, chunk_size: int, overlap: int) -> List[Dict]:
    chunks = []
    with sections_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            text = rec["text"].strip()
            toks = simple_tokenise(text)

            if len(toks) <= chunk_size:
                chunks.append({
                    "chunk_id": f'{rec["source_file"]}::{rec["chapter"]}::{rec["section"]}::{rec["subsection"]}::0',
                    "source_file": rec["source_file"],
                    "chapter": rec["chapter"],
                    "section": rec["section"],
                    "subsection": rec["subsection"],
                    "chunk_index": 0,
                    "text": text,
                })
            else:
                for i, chunk_tokens in enumerate(make_chunks_iter(toks, chunk_size, overlap)):
                    chunks.append({
                        "chunk_id": f'{rec["source_file"]}::{rec["chapter"]}::{rec["section"]}::{rec["subsection"]}::{i}',
                        "source_file": rec["source_file"],
                        "chapter": rec["chapter"],
                        "section": rec["section"],
                        "subsection": rec["subsection"],
                        "chunk_index": i,
                        "text": detokenise(chunk_tokens),
                    })
    return chunks


# ---------------------------------------------------------------------------
# Indexing
# ---------------------------------------------------------------------------

def build_faiss_index(
    chunks: List[Dict],
    model: SentenceTransformer,
    normalize: bool = True,
    index_type: str = "flat_ip",
) -> Tuple[faiss.Index, List[Dict]]:
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, normalize_embeddings=normalize, show_progress_bar=False)
    X = np.array(embeddings).astype("float32")
    dim = X.shape[1]
    if index_type == "flat_l2":
        index = faiss.IndexFlatL2(dim)
    else:
        index = faiss.IndexFlatIP(dim)
    index.add(X)
    return index, chunks


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def search_baseline(
    query: str, model: SentenceTransformer, index, k: int
) -> List[Tuple[float, int]]:
    q_emb = model.encode(query, normalize_embeddings=True).astype("float32")
    D, I = index.search(np.expand_dims(q_emb, axis=0), k=k)
    return [(float(s), int(i)) for s, i in zip(D[0], I[0])]


def expand_query(query: str) -> str:
    q = query.lower()
    if any(w in q for w in ["allowed", "allow", "use", "javascript", "react",
                             "framework", "language", "technology", "stack"]):
        return query + " allowed technologies technology constraints must be developed entirely with"
    if any(w in q for w in ["mark", "marked", "marking", "assessment", "grade",
                             "redistribution", "correction"]):
        return query + " assessment marking scheme individual mark team mark redistribution correction"
    if any(w in q for w in ["allocate", "allocation", "teams", "team",
                             "formation", "register"]):
        return query + " team allocation team formation register team feedback keats"
    return query


def heading_bias_fn(
    query: str,
    m: Dict,
    multiplier: float = 1.0,
    marking_mag: float = 0.06,
    alloc_mag: float = 0.04,
    tech_mag: float = 0.03,
) -> float:
    """Heading bias with configurable multiplier and per-category magnitudes."""
    q = query.lower()
    heading = f'{m.get("chapter", "")} {m.get("section", "")} {m.get("subsection", "")}'.lower()
    boost = 0.0
    if any(w in q for w in ["mark", "marked", "marking", "assessment", "grade"]):
        if any(w in heading for w in ["mark", "marking", "assessment"]):
            boost += marking_mag
    if any(w in q for w in ["allocate", "allocation", "teams", "team", "formation"]):
        if "allocation" in heading or "team" in heading or "formation" in heading:
            boost += alloc_mag
    if any(w in q for w in ["allowed", "allow", "use", "javascript", "react",
                             "framework", "language", "technology", "stack"]):
        if any(w in heading for w in ["technology", "tools", "constraints"]):
            boost += tech_mag
    return boost * multiplier


def detect_scope(query: str) -> Optional[str]:
    q = query.lower()
    if "small group project" in q or "small group" in q or re.search(r"\bsgp\b", q):
        return "small"
    if "major group project" in q or "major group" in q or re.search(r"\bmgp\b", q):
        return "major"
    if ("small" in q) and ("project" in q):
        return "small"
    if ("major" in q) and ("project" in q):
        return "major"
    return None


def filter_by_scope(
    retrieved: List[Tuple[float, Dict]], scope: str, min_count: int = 2,
) -> List[Tuple[float, Dict]]:
    def src(m: Dict) -> str:
        return str(m.get("source_file", "")).lower()
    def chap(m: Dict) -> str:
        return str(m.get("chapter", "")).lower()
    def is_sgp(m: Dict) -> bool:
        return ("small_group_project" in src(m)) or ("small group project" in chap(m))
    def is_mgp(m: Dict) -> bool:
        return ("major_group_project" in src(m)) or ("major group project" in chap(m))

    if scope == "small":
        sgp = [(s, m) for (s, m) in retrieved if is_sgp(m)]
        if len(sgp) >= min_count:
            return sgp
        return [(s, m) for (s, m) in retrieved if not is_mgp(m)]
    if scope == "major":
        mgp = [(s, m) for (s, m) in retrieved if is_mgp(m)]
        if len(mgp) >= min_count:
            return mgp
        return [(s, m) for (s, m) in retrieved if not is_sgp(m)]
    return retrieved


def search_configurable(
    query: str,
    model: SentenceTransformer,
    index,
    meta: List[Dict],
    k: int,
    use_expansion: bool = True,
    use_heading_bias: bool = True,
    use_scope_filter: bool = True,
    heading_multiplier: float = 1.0,
    marking_mag: float = 0.06,
    alloc_mag: float = 0.04,
    tech_mag: float = 0.03,
    scope_min_count: int = 2,
    wide_fetch_multiplier: int = 2,
    expand_fn=None,
    detect_scope_fn=None,
) -> List[Tuple[float, Dict]]:
    """Retrieval with all toggles, configurable magnitudes, and overridable functions."""
    _expand = expand_fn if expand_fn is not None else expand_query
    _detect = detect_scope_fn if detect_scope_fn is not None else detect_scope

    base = search_baseline(query, model, index, k * wide_fetch_multiplier)

    exp_hits: List[Tuple[float, int]] = []
    if use_expansion:
        exp = _expand(query)
        if exp != query:
            exp_hits = search_baseline(exp, model, index, k * wide_fetch_multiplier)

    best: Dict[int, float] = {}
    for score, idx in base + exp_hits:
        if idx not in best or score > best[idx]:
            best[idx] = score

    results: List[Tuple[float, Dict]] = []
    for idx, score in best.items():
        m = meta[idx]
        if use_heading_bias:
            score += heading_bias_fn(
                query, m, multiplier=heading_multiplier,
                marking_mag=marking_mag, alloc_mag=alloc_mag, tech_mag=tech_mag,
            )
        results.append((score, m))

    results.sort(key=lambda x: x[0], reverse=True)

    if use_scope_filter:
        scope = _detect(query)
        if scope:
            filtered = filter_by_scope(results, scope, min_count=scope_min_count)
            if len(filtered) >= scope_min_count:
                results = filtered

    return results[:k]


# ---------------------------------------------------------------------------
# Relevance
# ---------------------------------------------------------------------------

def is_relevant(meta_entry: Dict, item: Dict) -> bool:
    src = meta_entry.get("source_file", "").lower()
    chapter = meta_entry.get("chapter", "").lower()
    section = meta_entry.get("section", "").lower()
    subsection = meta_entry.get("subsection", "").lower()
    heading = f"{chapter} > {section} > {subsection}"

    expected_sources = [s.lower() for s in item.get("expected_sources", [])]
    expected_sections = [s.lower() for s in item.get("expected_sections", [])]

    source_match = any(exp_src in src for exp_src in expected_sources)
    section_match = any(
        all(part.strip() in heading for part in exp_sec.split(">"))
        for exp_sec in expected_sections
    )
    return source_match and section_match


def count_relevant_in_corpus(meta: List[Dict], item: Dict) -> int:
    return sum(1 for m in meta if is_relevant(m, item))


# ---------------------------------------------------------------------------
# Results I/O
# ---------------------------------------------------------------------------

def save_results(data: dict, filename: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / filename
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
    return path
