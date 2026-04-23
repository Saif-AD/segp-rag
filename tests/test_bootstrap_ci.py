"""
Test suite for Figure 4: Bootstrap Confidence Intervals.

Collects per-query scores for all retrieval metrics under the enhanced
configuration, then computes 95% bootstrap CIs via resampling.
Exports real results to tests/results/bootstrap_confidence_intervals.json.
"""

from __future__ import annotations

import random
from typing import Dict, List, Tuple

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
    average_precision,
    ndcg_at_k,
    hit_at_k,
)


N_RESAMPLES = 10_000
SEED = 42
K = 5


def _bootstrap_ci(
    scores: List[float], n_resamples: int = N_RESAMPLES, seed: int = SEED
) -> Tuple[float, float, float]:
    """Compute point estimate and 95% bootstrap CI for a list of scores."""
    n = len(scores)
    if n == 0:
        return 0.0, 0.0, 0.0
    point = sum(scores) / n
    rng = random.Random(seed)
    means = []
    for _ in range(n_resamples):
        indices = [rng.randint(0, n - 1) for _ in range(n)]
        means.append(sum(scores[i] for i in indices) / n)
    means.sort()
    lo = means[int(0.025 * n_resamples)]
    hi = means[int(0.975 * n_resamples)]
    return point, lo, hi


class TestBootstrapCI:
    """Generate real data for the bootstrap confidence intervals figure."""

    @pytest.fixture(scope="class")
    def per_query_scores(self, embedding_model, default_index_and_meta, eval_items):
        index, meta = default_index_and_meta
        answerable = [it for it in eval_items if not it.get("unanswerable", False)]

        scores: Dict[str, List[float]] = {
            "MRR": [], "MAP": [], "NDCG@5": [],
            "Hit@1": [], "Recall@5": [], "P@5": [],
        }

        for item in answerable:
            retrieved = search_configurable(
                item["query"], embedding_model, index, meta, k=K,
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

            scores["MRR"].append(reciprocal_rank(relevant_flags))
            scores["MAP"].append(average_precision(relevant_flags))
            scores["NDCG@5"].append(ndcg_at_k(graded, K))
            scores["Hit@1"].append(1.0 if hit_at_k(relevant_flags, 1) else 0.0)
            scores["Recall@5"].append(recall_at_k(relevant_flags, K, total_relevant))
            scores["P@5"].append(precision_at_k(relevant_flags, K))

        return scores

    @pytest.fixture(scope="class")
    def ci_results(self, per_query_scores):
        results = []
        for metric_name, values in per_query_scores.items():
            point, lo, hi = _bootstrap_ci(values)
            results.append({
                "metric": metric_name,
                "point_estimate": point,
                "ci_lower": lo,
                "ci_upper": hi,
                "n_queries": len(values),
                "per_query_scores": values,
            })
        save_results(
            {"experiment": "bootstrap_confidence_intervals", "results": results},
            "bootstrap_confidence_intervals.json",
        )
        return results

    def test_all_metrics_computed(self, ci_results):
        names = {r["metric"] for r in ci_results}
        assert "MRR" in names
        assert "NDCG@5" in names
        assert "Hit@1" in names
        assert "Recall@5" in names

    def test_ci_contains_point_estimate(self, ci_results):
        for r in ci_results:
            assert r["ci_lower"] <= r["point_estimate"] <= r["ci_upper"], (
                f"{r['metric']}: point={r['point_estimate']:.3f} "
                f"not in [{r['ci_lower']:.3f}, {r['ci_upper']:.3f}]"
            )

    def test_ci_width_is_plausible(self, ci_results):
        """CI width should be positive and not absurdly wide."""
        for r in ci_results:
            width = r["ci_upper"] - r["ci_lower"]
            assert width > 0, f"{r['metric']}: CI width is zero"
            assert width < 0.5, f"{r['metric']}: CI width too large ({width:.3f})"

    def test_point_estimates_are_reasonable(self, ci_results):
        for r in ci_results:
            assert 0.0 <= r["point_estimate"] <= 1.0

    def test_results_saved(self, ci_results):
        assert (RESULTS_DIR / "bootstrap_confidence_intervals.json").exists()
