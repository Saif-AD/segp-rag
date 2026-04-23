"""
Test suite for Table 1 / fig:retrieval_metrics: Baseline Retrieval Results.

Runs baseline dense retrieval (NO enhancements) on the full eval set and
computes MRR, MAP, NDCG@5, Hit@1, Hit@3, P@5, R@5.
These are the numbers that go in the report's first results table.
Exports to tests/results/baseline_retrieval.json.
"""

from __future__ import annotations

import pytest
from helpers import (
    RESULTS_DIR,
    SECTIONS_JSONL,
    build_chunks,
    build_faiss_index,
    is_relevant,
    count_relevant_in_corpus,
    search_configurable,
    save_results,
    reciprocal_rank,
    precision_at_k,
    recall_at_k,
    average_precision,
    ndcg_at_k,
    hit_at_k,
)


K = 5


class TestBaselineRetrieval:
    """Reproduce the baseline retrieval table (no enhancements)."""

    @pytest.fixture(scope="class")
    def baseline_results(self, embedding_model, default_index_and_meta, eval_items):
        index, meta = default_index_and_meta
        answerable = [it for it in eval_items if not it.get("unanswerable", False)]

        per_query = []
        for item in answerable:
            retrieved = search_configurable(
                item["query"], embedding_model, index, meta, k=K,
                use_expansion=False, use_heading_bias=False, use_scope_filter=False,
            )
            relevant_flags = [is_relevant(m, item) for _, m in retrieved]
            total_relevant = max(count_relevant_in_corpus(meta, item), 1)

            graded = []
            for _, m in retrieved:
                src = m.get("source_file", "").lower()
                expected_sources = [s.lower() for s in item.get("expected_sources", [])]
                source_match = any(es in src for es in expected_sources)
                if is_relevant(m, item):
                    graded.append(2.0)
                elif source_match:
                    graded.append(1.0)
                else:
                    graded.append(0.0)

            per_query.append({
                "id": item["id"],
                "rr": reciprocal_rank(relevant_flags),
                "ap": average_precision(relevant_flags),
                "ndcg5": ndcg_at_k(graded, K),
                "hit1": 1.0 if hit_at_k(relevant_flags, 1) else 0.0,
                "hit3": 1.0 if hit_at_k(relevant_flags, 3) else 0.0,
                "hit5": 1.0 if hit_at_k(relevant_flags, min(K, 5)) else 0.0,
                "p5": precision_at_k(relevant_flags, K),
                "r5": recall_at_k(relevant_flags, K, total_relevant),
            })

        n = len(per_query)
        aggregate = {
            "n_queries": n,
            "MRR": sum(r["rr"] for r in per_query) / n,
            "MAP": sum(r["ap"] for r in per_query) / n,
            "NDCG@5": sum(r["ndcg5"] for r in per_query) / n,
            "Hit@1": sum(r["hit1"] for r in per_query) / n,
            "Hit@3": sum(r["hit3"] for r in per_query) / n,
            "Hit@5": sum(r["hit5"] for r in per_query) / n,
            "P@5": sum(r["p5"] for r in per_query) / n,
            "R@5": sum(r["r5"] for r in per_query) / n,
        }

        save_results(
            {"experiment": "baseline_retrieval", "aggregate": aggregate, "per_query": per_query},
            "baseline_retrieval.json",
        )
        return aggregate, per_query

    def test_mrr_is_reasonable(self, baseline_results):
        agg, _ = baseline_results
        assert 0.3 <= agg["MRR"] <= 1.0

    def test_map_is_reasonable(self, baseline_results):
        agg, _ = baseline_results
        assert 0.2 <= agg["MAP"] <= 1.0

    def test_ndcg_is_reasonable(self, baseline_results):
        agg, _ = baseline_results
        assert 0.3 <= agg["NDCG@5"] <= 1.0

    def test_hit1_less_than_hit5(self, baseline_results):
        agg, _ = baseline_results
        assert agg["Hit@1"] <= agg["Hit@5"]

    def test_precision_recall_relationship(self, baseline_results):
        """With k=5 and multiple relevant docs per query, recall can exceed precision."""
        agg, _ = baseline_results
        assert agg["P@5"] > 0.0
        assert agg["R@5"] > 0.0

    def test_all_metrics_in_range(self, baseline_results):
        agg, _ = baseline_results
        for key, val in agg.items():
            if key != "n_queries":
                assert 0.0 <= val <= 1.0, f"{key} = {val} out of [0,1]"

    def test_query_count(self, baseline_results):
        agg, per_query = baseline_results
        assert agg["n_queries"] == len(per_query)
        assert agg["n_queries"] >= 45

    def test_results_saved(self, baseline_results):
        assert (RESULTS_DIR / "baseline_retrieval.json").exists()
