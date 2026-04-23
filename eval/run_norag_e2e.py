"""
Generator-only (no-retrieval) end-to-end baseline.

LLaMA-3.1-8B answers each of the 165 benchmark queries from parametric
knowledge alone, instructed to refuse when it cannot answer. Lower-bound
configuration of the three-way end-to-end comparison.

Outputs:
  eval/sweep_results/norag_e2e_results.jsonl   per-query records (empty
                                                retrieval context)
  eval/sweep_results/norag_e2e_baseline.csv    one-row aggregate table
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

_EVAL_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _EVAL_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))
sys.path.insert(0, str(_EVAL_DIR))

from llama_ollama import ollama_generate  # noqa: E402
from metrics import (  # noqa: E402
    answer_well_formed,
    is_refusal,
    refusal_accuracy,
    faithfulness_fragment_recall,
    citation_density,
    uncited_sentence_rate,
    citation_precision,
    citation_recall,
)

EVAL_SET = _EVAL_DIR / "eval_set_gold.jsonl"
SWEEP_RESULTS_DIR = _EVAL_DIR / "sweep_results"
OUT_JSONL = SWEEP_RESULTS_DIR / "norag_e2e_results.jsonl"
OUT_CSV = SWEEP_RESULTS_DIR / "norag_e2e_baseline.csv"

LLM_MODEL = "llama3.1:8b"

# Kept close to the refusal string used by the RAG build_prompt so that the
# refusal detector in metrics.is_refusal triggers on the same phrase in either
# configuration. The no-RAG prompt does NOT ask for [S#] tags because there is
# no retrieved context; any [S#] tag from the model would be a hallucination.
NORAG_PROMPT_TEMPLATE = """You are a handbook Q&A assistant for the King's College London Software Engineering Group Project (SEGP).
Answer the following question from your own knowledge.
If you cannot answer confidently, reply exactly: I can't find this in the handbook excerpts I retrieved.

Question: {query}

Required output format:
1) Write 2-4 short sentences.
2) Do not invent citation tags like [S1].
3) If unsure, use the refusal exactly as given above.
"""


def load_eval_set(path: Path) -> List[Dict]:
    items: List[Dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def main() -> None:
    eval_items = load_eval_set(EVAL_SET)
    print(f"No-RAG E2E evaluation: {len(eval_items)} queries, model={LLM_MODEL}")
    print("=" * 70)

    SWEEP_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    per_query: List[Dict] = []
    gen_time_total = 0.0

    for i, item in enumerate(eval_items):
        qid = item["id"]
        query = item["query"]
        scope = item.get("scope", "general")
        is_unanswerable = bool(item.get("unanswerable", False))
        gold_frags = item.get("gold_answer_fragments", [])

        prompt = NORAG_PROMPT_TEMPLATE.format(query=query)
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
            # citation P/R require ground-truth relevant indices, which do not
            # exist without retrieval. Leave as 0.0 and report as "n/a" in
            # downstream tables.

        result = {
            "id": qid,
            "query": query,
            "scope": scope,
            "unanswerable": is_unanswerable,
            "answer": answer,
            "retried": False,
            "rr": 0.0,
            "hit@1": False,
            "scope_contamination": 0.0,
            "scope_precision": 1.0,
            "relevant_sources": [],
            "relevant_indices": [],
            "retrieved_chunks": [],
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
                  f"{qid} refused={refused} wf={well_formed}  "
                  f"({gen_time_total:.1f}s elapsed)")

    # ---------------- aggregate ----------------
    n = len(per_query)
    answerable = [r for r in per_query if not r["unanswerable"]]
    answered = [r for r in answerable if not r["refused"]]
    n_ans = len(answered)

    agg = {
        "configuration": "no_retrieval",
        "llm_model": LLM_MODEL,
        "n_queries": n,
        "n_answerable": len(answerable),
        "n_answered": n_ans,
        "well_formedness": sum(1 for r in per_query if r["well_formed"]) / n if n else 0.0,
        "refusal_accuracy": sum(1 for r in per_query if r["refusal_correct"]) / n if n else 0.0,
        "faithfulness": (sum(r["faithfulness"] for r in answered) / n_ans) if n_ans else 0.0,
        "citation_precision": 0.0,
        "citation_recall": 0.0,
        "citation_density": (sum(r["citation_density"] for r in answered) / n_ans) if n_ans else 0.0,
        "uncited_sentence_rate": (sum(r["uncited_sentence_rate"] for r in answered) / n_ans) if n_ans else 1.0,
        "time_generation_s": round(gen_time_total, 2),
        "time_per_query_generation_s": round(gen_time_total / n, 3) if n else 0.0,
    }

    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for r in per_query:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    print(f"\nPer-query results: {OUT_JSONL}")

    write_header = not OUT_CSV.exists()
    row = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in agg.items()}
    with OUT_CSV.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    print(f"Aggregate row:     {OUT_CSV}")

    print("\n" + "=" * 70)
    print(f"No-retrieval E2E ({LLM_MODEL}) - 165-query benchmark")
    print("=" * 70)
    for key in ["n_queries", "n_answerable", "n_answered",
                "well_formedness", "refusal_accuracy", "faithfulness",
                "citation_precision", "citation_recall", "citation_density",
                "uncited_sentence_rate", "time_generation_s",
                "time_per_query_generation_s"]:
        v = agg[key]
        if isinstance(v, float):
            print(f"  {key:30s}: {v:.4f}")
        else:
            print(f"  {key:30s}: {v}")


if __name__ == "__main__":
    main()
