"""
Test suite for Figure 1 / Appendix Table: Overlap Ablation.

Runs chunking with overlap ∈ {0, 25, 50, 100} (chunk_size=350),
rebuilds the index for each, and evaluates MRR, MAP, Recall@5, Hit@5,
and chunk count. Covers both the wave-3 figure and the appendix table.
Exports real results to tests/results/overlap_ablation.json.
"""

from __future__ import annotations

import pytest
from helpers import (
    SECTIONS_JSONL,
    RESULTS_DIR,
    build_chunks,
    build_faiss_index,
    is_relevant,
    count_relevant_in_corpus,
    search_configurable,
    save_results,
    reciprocal_rank,
    recall_at_k,
    average_precision,
    hit_at_k,
)


OVERLAPS = [0, 25, 50, 100]
CHUNK_SIZE = 350
K = 5


def _evaluate_overlap(overlap, model, eval_items):
    chunks = build_chunks(SECTIONS_JSONL, CHUNK_SIZE, overlap)
    index, meta = build_faiss_index(chunks, model)

    answerable = [it for it in eval_items if not it.get("unanswerable", False)]
    rr_scores = []
    ap_scores = []
    recall_scores = []
    hit5_scores = []

    for item in answerable:
        retrieved = search_configurable(
            item["query"], model, index, meta, k=K,
            use_expansion=True, use_heading_bias=True, use_scope_filter=True,
        )
        relevant_flags = [is_relevant(m, item) for _, m in retrieved]
        total_relevant = max(count_relevant_in_corpus(meta, item), 1)

        rr_scores.append(reciprocal_rank(relevant_flags))
        ap_scores.append(average_precision(relevant_flags))
        recall_scores.append(recall_at_k(relevant_flags, K, total_relevant))
        hit5_scores.append(1.0 if hit_at_k(relevant_flags, min(K, 5)) else 0.0)

    n = len(answerable)
    return {
        "overlap": overlap,
        "n_chunks": len(chunks),
        "n_queries": n,
        "MRR": sum(rr_scores) / n,
        "MAP": sum(ap_scores) / n,
        "Recall@5": sum(recall_scores) / n,
        "Hit@5": sum(hit5_scores) / n,
        "per_query_rr": rr_scores,
        "per_query_recall5": recall_scores,
    }


class TestOverlapAblation:
    """Generate real data for the overlap ablation figure."""

    @pytest.fixture(scope="class")
    def ablation_results(self, embedding_model, eval_items):
        results = []
        for ov in OVERLAPS:
            results.append(_evaluate_overlap(ov, embedding_model, eval_items))
        save_results({"experiment": "overlap_ablation", "results": results},
                     "overlap_ablation.json")
        return results

    def test_all_overlaps_evaluated(self, ablation_results):
        assert len(ablation_results) == len(OVERLAPS)
        for r, expected_ov in zip(ablation_results, OVERLAPS):
            assert r["overlap"] == expected_ov

    def test_chunk_count_increases_with_overlap(self, ablation_results):
        """More overlap should generally produce more chunks."""
        counts = [r["n_chunks"] for r in ablation_results]
        for i in range(1, len(counts)):
            assert counts[i] >= counts[i - 1], (
                f"Chunk count should not decrease: overlap={OVERLAPS[i]} "
                f"has {counts[i]} < {counts[i-1]}"
            )

    def test_mrr_is_reasonable(self, ablation_results):
        for r in ablation_results:
            assert 0.0 <= r["MRR"] <= 1.0, f"MRR out of range for overlap={r['overlap']}"
            assert r["MRR"] > 0.1, f"MRR suspiciously low ({r['MRR']:.3f}) for overlap={r['overlap']}"

    def test_recall_is_reasonable(self, ablation_results):
        for r in ablation_results:
            assert 0.0 <= r["Recall@5"] <= 1.0
            assert r["Recall@5"] > 0.1, f"Recall@5 suspiciously low for overlap={r['overlap']}"

    def test_default_overlap_competitive(self, ablation_results):
        """The default overlap=50 should perform within 5% of the best."""
        mrrs = {r["overlap"]: r["MRR"] for r in ablation_results}
        best_mrr = max(mrrs.values())
        assert mrrs[50] >= best_mrr * 0.95, (
            f"overlap=50 MRR ({mrrs[50]:.3f}) is more than 5% below "
            f"best ({best_mrr:.3f})"
        )

    def test_map_computed(self, ablation_results):
        """MAP should be present and reasonable for all configs."""
        for r in ablation_results:
            assert "MAP" in r
            assert 0.0 <= r["MAP"] <= 1.0

    def test_hit5_computed(self, ablation_results):
        """Hit@5 should be present and reasonable for all configs."""
        for r in ablation_results:
            assert "Hit@5" in r
            assert 0.0 <= r["Hit@5"] <= 1.0
            assert r["Hit@5"] >= r["MRR"] - 0.1

    def test_results_saved(self, ablation_results):
        assert (RESULTS_DIR / "overlap_ablation.json").exists()
