"""
BM25 + LLaMA-3.1-8B end-to-end baseline.

Feeds the top-5 BM25 chunks into the same prompt builder used by the dense
RAG pipeline (src/chat_llama_cli.build_prompt), so only the retrieval
backend differs from the dense scope-aware end-to-end run.

BM25Okapi is deterministic, so the sweep is re-scored in-process to recover
chunk text (the bm25_baseline.jsonl records rank/score/source/heading only).
Top-5 ordering is cross-checked against bm25_baseline.jsonl.

Outputs:
  eval/sweep_results/bm25_e2e_results.jsonl   per-query records
  eval/sweep_results/bm25_e2e_baseline.csv    one-row aggregate table
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from rank_bm25 import BM25Okapi

_EVAL_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _EVAL_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))
sys.path.insert(0, str(_PROJECT_ROOT / "tests"))
sys.path.insert(0, str(_EVAL_DIR))

from chat_llama_cli import build_prompt  # noqa: E402
from llama_ollama import ollama_generate  # noqa: E402
from helpers import (  # noqa: E402
    build_chunks,
    is_relevant,
    SECTIONS_JSONL,
)
from metrics import (  # noqa: E402
    reciprocal_rank,
    hit_at_k,
    scope_contamination_rate,
    scope_precision,
    answer_well_formed,
    is_refusal,
    refusal_accuracy,
    faithfulness_fragment_recall,
    citation_density,
    uncited_sentence_rate,
    citation_precision,
    citation_recall,
)
from run_bm25_baseline import tokenise, CHUNK_SIZE, OVERLAP, TOP_K  # noqa: E402

EVAL_SET = _EVAL_DIR / "eval_set_gold.jsonl"
SWEEP_RESULTS_DIR = _EVAL_DIR / "sweep_results"
BM25_JSONL = SWEEP_RESULTS_DIR / "bm25_baseline.jsonl"
OUT_JSONL = SWEEP_RESULTS_DIR / "bm25_e2e_results.jsonl"
OUT_CSV = SWEEP_RESULTS_DIR / "bm25_e2e_baseline.csv"

LLM_MODEL = "llama3.1:8b"
CONTEXT_SOURCES = 4  # match the dense pipeline's prompt context size


def load_eval_set(path: Path) -> List[Dict]:
    items: List[Dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def load_bm25_baseline(path: Path) -> Dict[str, Dict]:
    records: Dict[str, Dict] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                records[rec["id"]] = rec
    return records


def bm25_top_k(
    bm25: BM25Okapi, chunks: List[Dict], query: str, k: int,
) -> List[Tuple[float, Dict]]:
    scores = bm25.get_scores(tokenise(query))
    if len(scores) <= k:
        top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    else:
        part = np.argpartition(-scores, k)[:k]
        top_idx = list(part[np.argsort(-scores[part])])
    return [(float(scores[i]), chunks[int(i)]) for i in top_idx]


def main() -> None:
    print(f"Loading chunks (chunk_size={CHUNK_SIZE}, overlap={OVERLAP}) ...")
    chunks = build_chunks(SECTIONS_JSONL, CHUNK_SIZE, OVERLAP)
    print(f"  {len(chunks)} chunks")

    print("Building BM25Okapi index ...")
    bm25 = BM25Okapi([tokenise(c["text"]) for c in chunks])

    eval_items = load_eval_set(EVAL_SET)
    bm25_records = load_bm25_baseline(BM25_JSONL)
    print(f"Eval queries: {len(eval_items)}    BM25 records: {len(bm25_records)}")
    print(f"Generator: {LLM_MODEL}    context_sources: {CONTEXT_SOURCES}")
    print("=" * 70)

    SWEEP_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    per_query: List[Dict] = []
    gen_time_total = 0.0
    mismatch_count = 0

    for i, item in enumerate(eval_items):
        qid = item["id"]
        query = item["query"]
        scope = item.get("scope", "general")
        is_unanswerable = bool(item.get("unanswerable", False))
        gold_frags = item.get("gold_answer_fragments", [])

        retrieved_full = bm25_top_k(bm25, chunks, query, TOP_K)

        # Sanity-check ordering matches the already-reported bm25_baseline.jsonl
        # top-5 (only for answerable queries, which are what BM25 baseline scored).
        cached = bm25_records.get(qid)
        if cached and not is_unanswerable:
            cached_top = [(r["source"], r["heading"]) for r in cached["top_results"]]
            fresh_top = [
                (m.get("source_file", ""),
                 f'{m.get("chapter", "")} > {m.get("section", "")} > {m.get("subsection", "")}')
                for _, m in retrieved_full
            ]
            if cached_top != fresh_top:
                mismatch_count += 1

        retrieved_for_gen = retrieved_full[:CONTEXT_SOURCES]
        prompt, source_labels, _ = build_prompt(query, retrieved_for_gen)

        relevant_flags = [
            is_relevant(m, item) for _, m in retrieved_for_gen
        ] if not is_unanswerable else []
        relevant_indices = [
            idx + 1 for idx, flag in enumerate(relevant_flags) if flag
        ]

        contam = 0.0
        s_prec = 1.0
        if scope in ("sgp", "mgp"):
            sources = [m.get("source_file", "") for _, m in retrieved_for_gen]
            contam = scope_contamination_rate(sources, scope)
            s_prec = scope_precision([m for _, m in retrieved_for_gen], scope)

        t0 = time.perf_counter()
        try:
            answer = ollama_generate(prompt, model=LLM_MODEL)
        except Exception as exc:
            answer = f"[GENERATION_ERROR: {str(exc)[:200]}]"
        gen_time_total += time.perf_counter() - t0

        well_formed = answer_well_formed(answer)
        refused = is_refusal(answer)
        ref_correct, ref_label = refusal_accuracy(answer, is_unanswerable)

        faithfulness = 0.0
        cite_dens = 0.0
        uncited = 1.0
        cite_prec = 0.0
        cite_rec = 0.0
        if not is_unanswerable and not refused:
            faithfulness = faithfulness_fragment_recall(answer, gold_frags)
            cite_dens = citation_density(answer)
            uncited = uncited_sentence_rate(answer)
            if relevant_indices:
                cite_prec = citation_precision(answer, relevant_indices)
                cite_rec = citation_recall(answer, relevant_indices)

        result = {
            "id": qid,
            "query": query,
            "scope": scope,
            "unanswerable": is_unanswerable,
            "answer": answer,
            "retried": False,
            "rr": reciprocal_rank(relevant_flags) if relevant_flags else 0.0,
            "hit@1": hit_at_k(relevant_flags, 1) if relevant_flags else False,
            "scope_contamination": contam,
            "scope_precision": s_prec,
            "relevant_sources": source_labels,
            "relevant_indices": relevant_indices,
            "retrieved_chunks": [
                {
                    "rank": r + 1,
                    "score": score,
                    "source_file": m.get("source_file", ""),
                    "heading": (
                        f'{m.get("chapter", "")} > '
                        f'{m.get("section", "")} > '
                        f'{m.get("subsection", "")}'
                    ),
                    "chunk_id": m.get("chunk_id", ""),
                }
                for r, (score, m) in enumerate(retrieved_for_gen)
            ],
            "well_formed": well_formed,
            "refused": refused,
            "refusal_correct": ref_correct,
            "refusal_label": ref_label,
            "faithfulness": faithfulness,
            "citation_density": cite_dens,
            "uncited_sentence_rate": uncited,
            "citation_precision": cite_prec,
            "citation_recall": cite_rec,
            "gold_fragments": gold_frags,
        }
        per_query.append(result)

        if (i + 1) % 10 == 0 or i == len(eval_items) - 1:
            print(f"  [{i + 1:3d}/{len(eval_items)}] "
                  f"{qid} refused={refused} wf={well_formed} "
                  f"faith={faithfulness:.2f}  "
                  f"({gen_time_total:.1f}s elapsed)")

    if mismatch_count:
        print(f"\n[warn] {mismatch_count} queries had top-5 ordering drift vs "
              f"bm25_baseline.jsonl; metrics still valid because the fresh "
              f"BM25 scores are used end-to-end.")
    else:
        print("\n[ok] Fresh BM25 top-5 matches bm25_baseline.jsonl on every "
              "answerable query.")

    # ---------------- aggregate ----------------
    n = len(per_query)
    answerable = [r for r in per_query if not r["unanswerable"]]
    answered = [r for r in answerable if not r["refused"]]
    n_a = len(answerable)
    n_ans = len(answered)

    cite_p_vals = [r["citation_precision"] for r in answered if r["relevant_indices"]]
    cite_r_vals = [r["citation_recall"] for r in answered if r["relevant_indices"]]

    agg = {
        "configuration": "bm25_retrieval",
        "llm_model": LLM_MODEL,
        "n_queries": n,
        "n_answerable": n_a,
        "n_answered": n_ans,
        "MRR": (sum(r["rr"] for r in answerable) / n_a) if n_a else 0.0,
        "hit@1": (sum(1 for r in answerable if r["hit@1"]) / n_a) if n_a else 0.0,
        "well_formedness": sum(1 for r in per_query if r["well_formed"]) / n if n else 0.0,
        "refusal_accuracy": sum(1 for r in per_query if r["refusal_correct"]) / n if n else 0.0,
        "faithfulness": (sum(r["faithfulness"] for r in answered) / n_ans) if n_ans else 0.0,
        "citation_precision": (sum(cite_p_vals) / len(cite_p_vals)) if cite_p_vals else 0.0,
        "citation_recall": (sum(cite_r_vals) / len(cite_r_vals)) if cite_r_vals else 0.0,
        "citation_density": (sum(r["citation_density"] for r in answered) / n_ans) if n_ans else 0.0,
        "uncited_sentence_rate": (sum(r["uncited_sentence_rate"] for r in answered) / n_ans) if n_ans else 1.0,
        "time_generation_s": round(gen_time_total, 2),
        "time_per_query_generation_s": round(gen_time_total / n, 3) if n else 0.0,
    }

    scoped = [r for r in per_query if r["scope"] in ("sgp", "mgp")]
    if scoped:
        ns = len(scoped)
        agg["scope_contamination"] = sum(r["scope_contamination"] for r in scoped) / ns
        agg["scope_precision"] = sum(r["scope_precision"] for r in scoped) / ns

    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for r in per_query:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    print(f"\nPer-query results: {OUT_JSONL}")

    row = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in agg.items()}
    write_header = not OUT_CSV.exists()
    with OUT_CSV.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    print(f"Aggregate row:     {OUT_CSV}")

    print("\n" + "=" * 70)
    print(f"BM25 + {LLM_MODEL} E2E - 165-query benchmark")
    print("=" * 70)
    for key in ["n_queries", "n_answerable", "n_answered", "MRR", "hit@1",
                "well_formedness", "refusal_accuracy", "faithfulness",
                "citation_precision", "citation_recall", "citation_density",
                "uncited_sentence_rate", "scope_contamination",
                "scope_precision", "time_generation_s",
                "time_per_query_generation_s"]:
        if key in agg:
            v = agg[key]
            if isinstance(v, float):
                print(f"  {key:30s}: {v:.4f}")
            else:
                print(f"  {key:30s}: {v}")


if __name__ == "__main__":
    main()
