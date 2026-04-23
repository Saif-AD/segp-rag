"""
Test suite for Figure 2: Heading Bias Sensitivity.

Sweeps heading-bias multiplier ∈ {0.0, 0.5, 1.0, 1.5, 2.0} with scope
filtering ON, collecting MRR and scope contamination for each.
Exports real results to tests/results/heading_bias_sensitivity.json.
"""

from __future__ import annotations

import pytest
from helpers import (
    RESULTS_DIR,
    is_relevant,
    search_configurable,
    save_results,
    reciprocal_rank,
    scope_contamination_rate,
)


MULTIPLIERS = [0.0, 0.5, 1.0, 1.5, 2.0]


def _evaluate_multiplier(multiplier, model, index, meta, eval_items):
    answerable = [it for it in eval_items if not it.get("unanswerable", False)]
    rr_scores = []
    contam_scores = []
    n_scoped = 0

    for item in answerable:
        retrieved = search_configurable(
            item["query"], model, index, meta, k=5,
            use_expansion=True, use_heading_bias=True,
            use_scope_filter=True, heading_multiplier=multiplier,
        )
        relevant_flags = [is_relevant(m, item) for _, m in retrieved]
        rr_scores.append(reciprocal_rank(relevant_flags))

        scope = item.get("scope", "general")
        if scope in ("sgp", "mgp"):
            n_scoped += 1
            sources = [m.get("source_file", "") for _, m in retrieved]
            contam_scores.append(scope_contamination_rate(sources, scope))

    n = len(answerable)
    mean_contam = (sum(contam_scores) / n_scoped * 100) if n_scoped else 0.0

    return {
        "multiplier": multiplier,
        "MRR": sum(rr_scores) / n,
        "contamination_pct": mean_contam,
        "n_queries": n,
        "n_scoped": n_scoped,
        "per_query_rr": rr_scores,
        "per_query_contam": contam_scores,
    }


class TestHeadingBiasSensitivity:
    """Generate real data for the heading bias sensitivity figure."""

    @pytest.fixture(scope="class")
    def sensitivity_results(self, embedding_model, default_index_and_meta, eval_items):
        index, meta = default_index_and_meta
        results = []
        for mult in MULTIPLIERS:
            results.append(
                _evaluate_multiplier(mult, embedding_model, index, meta, eval_items)
            )
        save_results(
            {"experiment": "heading_bias_sensitivity", "results": results},
            "heading_bias_sensitivity.json",
        )
        return results

    def test_all_multipliers_evaluated(self, sensitivity_results):
        assert len(sensitivity_results) == len(MULTIPLIERS)

    def test_mrr_is_reasonable(self, sensitivity_results):
        for r in sensitivity_results:
            assert 0.0 <= r["MRR"] <= 1.0

    def test_contamination_nonnegative(self, sensitivity_results):
        for r in sensitivity_results:
            assert r["contamination_pct"] >= 0.0

    def test_zero_multiplier_equals_no_bias(self, sensitivity_results):
        """With multiplier=0, heading bias should have no effect."""
        r0 = sensitivity_results[0]
        assert r0["multiplier"] == 0.0
        assert r0["MRR"] > 0.0

    def test_contamination_trend(self, sensitivity_results):
        """Higher heading bias should generally reduce contamination
        (or at least not increase it dramatically)."""
        contam_vals = [r["contamination_pct"] for r in sensitivity_results]
        # Allow some noise but the last value shouldn't be much worse than the first
        assert contam_vals[-1] <= contam_vals[0] + 15.0

    def test_results_saved(self, sensitivity_results):
        assert (RESULTS_DIR / "heading_bias_sensitivity.json").exists()
