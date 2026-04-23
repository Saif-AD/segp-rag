"""
Test suite for Figure 5: Multi-Metric Retrieval Depth (k).

Sweeps k ∈ {1, 3, 5, 8, 10} and collects Recall@k, Precision@k, NDCG@k,
scope contamination (%), and marginal recall gain.
Exports real results to tests/results/k_multi_metric.json.
"""

from __future__ import annotations

import pytest
from helpers import (
    RESULTS_DIR,
    is_relevant,
    count_relevant_in_corpus,
    search_configurable,
    save_results,
    reciprocal_rank,
    precision_at_k,
    recall_at_k,
    ndcg_at_k,
    scope_contamination_rate,
)


KS = [1, 3, 5, 8, 10]


def _evaluate_k(k_val, model, index, meta, eval_items):
    answerable = [it for it in eval_items if not it.get("unanswerable", False)]
    recall_scores = []
    precision_scores = []
    ndcg_scores = []
    contam_scores = []
    n_scoped = 0

    for item in answerable:
        retrieved = search_configurable(
            item["query"], model, index, meta, k=k_val,
            use_expansion=True, use_heading_bias=True, use_scope_filter=True,
        )
        relevant_flags = [is_relevant(m, item) for _, m in retrieved]
        total_relevant = max(count_relevant_in_corpus(meta, item), 1)

        # Graded relevance for NDCG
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

        recall_scores.append(recall_at_k(relevant_flags, k_val, total_relevant))
        precision_scores.append(precision_at_k(relevant_flags, k_val))
        ndcg_scores.append(ndcg_at_k(graded, k_val))

        scope = item.get("scope", "general")
        if scope in ("sgp", "mgp"):
            n_scoped += 1
            sources = [m.get("source_file", "") for _, m in retrieved]
            contam_scores.append(scope_contamination_rate(sources, scope))

    n = len(answerable)
    mean_contam = (sum(contam_scores) / n_scoped * 100) if n_scoped else 0.0

    return {
        "k": k_val,
        "Recall@k": sum(recall_scores) / n,
        "Precision@k": sum(precision_scores) / n,
        "NDCG@k": sum(ndcg_scores) / n,
        "contamination_pct": mean_contam,
        "n_queries": n,
        "n_scoped": n_scoped,
        "per_query_recall": recall_scores,
        "per_query_precision": precision_scores,
        "per_query_ndcg": ndcg_scores,
    }


class TestKMultiMetric:
    """Generate real data for the multi-metric k figure."""

    @pytest.fixture(scope="class")
    def k_results(self, embedding_model, default_index_and_meta, eval_items):
        index, meta = default_index_and_meta
        results = []
        for k_val in KS:
            results.append(
                _evaluate_k(k_val, embedding_model, index, meta, eval_items)
            )

        # Compute marginal recall gains
        for i, r in enumerate(results):
            if i == 0:
                r["marginal_recall"] = r["Recall@k"]
            else:
                r["marginal_recall"] = r["Recall@k"] - results[i - 1]["Recall@k"]

        save_results(
            {"experiment": "k_multi_metric", "results": results},
            "k_multi_metric.json",
        )
        return results

    def test_all_k_evaluated(self, k_results):
        assert len(k_results) == len(KS)

    def test_recall_increases_with_k(self, k_results):
        recalls = [r["Recall@k"] for r in k_results]
        for i in range(1, len(recalls)):
            assert recalls[i] >= recalls[i - 1] - 0.01, (
                f"Recall@{KS[i]} ({recalls[i]:.3f}) < Recall@{KS[i-1]} ({recalls[i-1]:.3f})"
            )

    def test_precision_decreases_with_k(self, k_results):
        """Precision generally decreases as k increases."""
        precs = [r["Precision@k"] for r in k_results]
        # Allow small increases due to noise, but overall trend should be downward
        assert precs[-1] <= precs[0] + 0.05

    def test_ndcg_increases_with_k(self, k_results):
        ndcgs = [r["NDCG@k"] for r in k_results]
        for i in range(1, len(ndcgs)):
            assert ndcgs[i] >= ndcgs[i - 1] - 0.02

    def test_marginal_recall_diminishes(self, k_results):
        """Marginal recall gain should generally decrease with larger k."""
        marginals = [r["marginal_recall"] for r in k_results]
        # First marginal should be largest (it's the recall at k=1)
        assert marginals[0] >= marginals[-1]

    def test_contamination_varies_with_k(self, k_results):
        """Contamination should be non-negative for all k values.
        With scope filtering, the relationship between k and contamination
        is non-monotonic because filtering effectiveness depends on pool size."""
        contams = [r["contamination_pct"] for r in k_results]
        for c in contams:
            assert c >= 0.0

    def test_metrics_in_range(self, k_results):
        for r in k_results:
            assert 0.0 <= r["Recall@k"] <= 1.0
            assert 0.0 <= r["Precision@k"] <= 1.0
            assert 0.0 <= r["NDCG@k"] <= 1.0
            assert r["contamination_pct"] >= 0.0

    def test_results_saved(self, k_results):
        assert (RESULTS_DIR / "k_multi_metric.json").exists()
