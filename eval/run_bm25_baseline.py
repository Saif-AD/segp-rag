"""
Okapi BM25 retrieval baseline over the 165-query benchmark.

Re-uses the chunk corpus produced by the FAISS chunking pipeline and the
retrieval-metric suite in eval/metrics.py; only the retrieval backend is
swapped.

Outputs:
  eval/sweep_results/bm25_baseline.jsonl  per-query results
  eval/sweep_results/bm25_baseline.csv    one-row aggregate table
"""

from __future__ import annotations

import csv
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

from rank_bm25 import BM25Okapi

_EVAL_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _EVAL_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))
sys.path.insert(0, str(_PROJECT_ROOT / "tests"))
sys.path.insert(0, str(_EVAL_DIR))

from helpers import (  # noqa: E402
    build_chunks,
    is_relevant,
    count_relevant_in_corpus,
    SECTIONS_JSONL,
    EVAL_SET_PATH,
)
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

SWEEP_RESULTS_DIR = _EVAL_DIR / "sweep_results"
OUT_JSONL = SWEEP_RESULTS_DIR / "bm25_baseline.jsonl"
OUT_CSV = SWEEP_RESULTS_DIR / "bm25_baseline.csv"

# Match the Group 3 baseline cell in Table 8.1: chunk_size=350, overlap=50.
CHUNK_SIZE = 350
OVERLAP = 50
TOP_K = 5

# Simple lexical tokeniser: lowercase, split on anything non-alphanumeric.
# Applied identically to both chunks and queries to keep the comparison fair.
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def tokenise(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


def load_eval_set(path: Path) -> List[Dict]:
    items = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def evaluate_bm25(
    eval_items: List[Dict],
    bm25: BM25Okapi,
    meta: List[Dict],
    k: int = TOP_K,
) -> Tuple[List[Dict], Dict[str, float], float]:
    per_query: List[Dict] = []
    total_retrieval_time = 0.0

    for item in eval_items:
        if item.get("unanswerable", False):
            continue

        qid = item["id"]
        query = item["query"]
        scope = item.get("scope", "general")
        q_tokens = tokenise(query)

        t0 = time.perf_counter()
        scores = bm25.get_scores(q_tokens)
        # argpartition for top-k then sort those k indices by score desc.
        if len(scores) <= k:
            top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        else:
            import numpy as np
            part = np.argpartition(-scores, k)[:k]
            top_idx = list(part[np.argsort(-scores[part])])
        total_retrieval_time += time.perf_counter() - t0

        hits = [(float(scores[i]), int(i)) for i in top_idx]
        retrieved_metas = [meta[idx] for _, idx in hits]
        relevant_flags = [is_relevant(m, item) for m in retrieved_metas]
        total_relevant = max(count_relevant_in_corpus(meta, item), 1)

        graded = []
        for m in retrieved_metas:
            src = m.get("source_file", "").lower()
            expected_sources = [s.lower() for s in item.get("expected_sources", [])]
            source_match = any(es in src for es in expected_sources)
            if is_relevant(m, item):
                graded.append(2.0)
            elif source_match:
                graded.append(1.0)
            else:
                graded.append(0.0)

        contam = 0.0
        s_prec = 1.0
        if scope in ("sgp", "mgp"):
            sources = [m.get("source_file", "") for m in retrieved_metas]
            contam = scope_contamination_rate(sources, scope)
            s_prec = scope_precision(retrieved_metas, scope)

        result = {
            "id": qid,
            "query": query,
            "scope": scope,
            "relevant_flags": relevant_flags,
            "total_relevant": total_relevant,
            "graded_relevance": graded,
            "rr": reciprocal_rank(relevant_flags),
            "ap": average_precision(relevant_flags),
            "ndcg@k": ndcg_at_k(graded, k),
            "hit@1": hit_at_k(relevant_flags, 1),
            "hit@3": hit_at_k(relevant_flags, 3),
            "hit@5": hit_at_k(relevant_flags, min(k, 5)),
            f"P@{k}": precision_at_k(relevant_flags, k),
            f"R@{k}": recall_at_k(relevant_flags, k, total_relevant),
            "scope_contamination": contam,
            "scope_precision": s_prec,
            "top_results": [
                {
                    "rank": i + 1,
                    "score": score,
                    "source": meta[idx].get("source_file", ""),
                    "heading": (
                        f'{meta[idx].get("chapter", "")} > '
                        f'{meta[idx].get("section", "")} > '
                        f'{meta[idx].get("subsection", "")}'
                    ),
                    "relevant": rel,
                }
                for i, ((score, idx), rel) in enumerate(zip(hits, relevant_flags))
            ],
        }
        per_query.append(result)

    n = len(per_query)
    if n == 0:
        return per_query, {}, total_retrieval_time

    scoped = [r for r in per_query if r["scope"] in ("sgp", "mgp")]
    n_scoped = len(scoped)

    agg = {
        "n_queries": n,
        "k": k,
        "MRR": sum(r["rr"] for r in per_query) / n,
        "MAP": sum(r["ap"] for r in per_query) / n,
        "NDCG_5": sum(r["ndcg@k"] for r in per_query) / n,
        "Hit_1": sum(1 for r in per_query if r["hit@1"]) / n,
        "Hit_3": sum(1 for r in per_query if r["hit@3"]) / n,
        "Hit_5": sum(1 for r in per_query if r["hit@5"]) / n,
        "P_5": sum(r[f"P@{k}"] for r in per_query) / n,
        "R_5": sum(r[f"R@{k}"] for r in per_query) / n,
        "scope_contamination": (
            sum(r["scope_contamination"] for r in scoped) / n_scoped
            if n_scoped else 0.0
        ),
        "scope_precision": (
            sum(r["scope_precision"] for r in scoped) / n_scoped
            if n_scoped else 1.0
        ),
        "n_scoped_queries": n_scoped,
    }
    return per_query, agg, total_retrieval_time


def main() -> None:
    print(f"Loading chunks (chunk_size={CHUNK_SIZE}, overlap={OVERLAP}) ...")
    t0 = time.perf_counter()
    chunks = build_chunks(SECTIONS_JSONL, CHUNK_SIZE, OVERLAP)
    print(f"  {len(chunks)} chunks loaded in {time.perf_counter() - t0:.1f}s")

    print("Tokenising and building BM25Okapi index ...")
    t0 = time.perf_counter()
    tokenised_corpus = [tokenise(c["text"]) for c in chunks]
    bm25 = BM25Okapi(tokenised_corpus)
    build_s = time.perf_counter() - t0
    print(f"  indexed {len(tokenised_corpus)} documents in {build_s:.1f}s")

    eval_items = load_eval_set(EVAL_SET_PATH)
    print(f"Loaded {len(eval_items)} eval queries from {EVAL_SET_PATH.name}")

    per_query, agg, retr_time = evaluate_bm25(eval_items, bm25, chunks, k=TOP_K)
    agg["time_indexing_s"] = round(build_s, 3)
    agg["time_retrieval_s"] = round(retr_time, 3)
    agg["time_per_query_retrieval_ms"] = (
        round((retr_time / agg["n_queries"]) * 1000, 3)
        if agg.get("n_queries") else 0
    )

    # Per-query JSONL
    SWEEP_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for r in per_query:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    print(f"\nPer-query results: {OUT_JSONL}")

    # Aggregate CSV (single-row)
    row = {
        "retriever": "bm25_okapi",
        "tokeniser": "lowercase_alphanum",
        "chunk_size": CHUNK_SIZE,
        "overlap": OVERLAP,
        "k": TOP_K,
        **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in agg.items()},
    }
    write_header = not OUT_CSV.exists()
    with OUT_CSV.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    print(f"Aggregate row:     {OUT_CSV}")

    print("\n" + "=" * 60)
    print("BM25 (Okapi) retrieval evaluation - 165-query benchmark")
    print("=" * 60)
    for key in ["n_queries", "MRR", "MAP", "NDCG_5", "Hit_1", "Hit_3", "Hit_5",
                "P_5", "R_5", "scope_contamination", "scope_precision",
                "n_scoped_queries", "time_indexing_s", "time_retrieval_s",
                "time_per_query_retrieval_ms"]:
        if key in agg:
            v = agg[key]
            if isinstance(v, float):
                print(f"  {key:30s}: {v:.4f}")
            else:
                print(f"  {key:30s}: {v}")


if __name__ == "__main__":
    main()
