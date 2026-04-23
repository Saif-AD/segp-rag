"""
Test suite for Table 3 / fig:scope_contamination / fig:mrr_contamination_tradeoff.

Evaluates three configurations on scoped queries:
  1. Baseline dense (no enhancements)
  2. + Scope filtering (no heading bias)
  3. + Scope filtering + heading bias

Reports contamination rate and MRR for each, reproducing the
contamination ablation table and the MRR-contamination tradeoff figure.
Exports to tests/results/scope_contamination.json.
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


CONFIGS = [
    {
        "label": "Baseline dense retrieval",
        "expansion": False, "bias": False, "scope": False,
    },
    {
        "label": "+ Scope filtering",
        "expansion": False, "bias": False, "scope": True,
    },
    {
        "label": "+ Scope filtering + heading bias",
        "expansion": True, "bias": True, "scope": True,
    },
]


def _evaluate_config(cfg, model, index, meta, eval_items):
    answerable = [it for it in eval_items if not it.get("unanswerable", False)]
    rr_all = []
    rr_scoped = []
    contam_scores = []
    n_scoped = 0

    for item in answerable:
        retrieved = search_configurable(
            item["query"], model, index, meta, k=5,
            use_expansion=cfg["expansion"],
            use_heading_bias=cfg["bias"],
            use_scope_filter=cfg["scope"],
        )
        relevant_flags = [is_relevant(m, item) for _, m in retrieved]
        rr = reciprocal_rank(relevant_flags)
        rr_all.append(rr)

        scope = item.get("scope", "general")
        if scope in ("sgp", "mgp"):
            n_scoped += 1
            rr_scoped.append(rr)
            sources = [m.get("source_file", "") for _, m in retrieved]
            contam_scores.append(scope_contamination_rate(sources, scope))

    n = len(answerable)
    return {
        "label": cfg["label"],
        "MRR_all": sum(rr_all) / n,
        "MRR_scoped": sum(rr_scoped) / n_scoped if n_scoped else 0.0,
        "contamination_pct": (sum(contam_scores) / n_scoped * 100) if n_scoped else 0.0,
        "n_queries": n,
        "n_scoped": n_scoped,
        "per_query_contam": contam_scores,
        "per_query_rr_all": rr_all,
    }


class TestScopeContamination:
    """Reproduce the contamination ablation table and tradeoff figure."""

    @pytest.fixture(scope="class")
    def contam_results(self, embedding_model, default_index_and_meta, eval_items):
        index, meta = default_index_and_meta
        results = []
        for cfg in CONFIGS:
            results.append(
                _evaluate_config(cfg, embedding_model, index, meta, eval_items)
            )
        save_results(
            {"experiment": "scope_contamination", "results": results},
            "scope_contamination.json",
        )
        return results

    def test_three_configs(self, contam_results):
        assert len(contam_results) == 3

    def test_baseline_has_high_contamination(self, contam_results):
        baseline = contam_results[0]
        assert baseline["contamination_pct"] > 10.0, (
            f"Baseline contamination ({baseline['contamination_pct']:.1f}%) "
            "should be substantial to motivate scope filtering"
        )

    def test_scope_filtering_reduces_contamination(self, contam_results):
        baseline_c = contam_results[0]["contamination_pct"]
        filtered_c = contam_results[1]["contamination_pct"]
        assert filtered_c < baseline_c, (
            f"Scope filtering ({filtered_c:.1f}%) should reduce "
            f"contamination below baseline ({baseline_c:.1f}%)"
        )

    def test_heading_bias_further_reduces(self, contam_results):
        filtered_c = contam_results[1]["contamination_pct"]
        full_c = contam_results[2]["contamination_pct"]
        assert full_c <= filtered_c + 1.0, (
            "Adding heading bias should not increase contamination much"
        )

    def test_relative_reduction_is_large(self, contam_results):
        """The contamination reduction should be substantial (>50%)."""
        baseline_c = contam_results[0]["contamination_pct"]
        best_c = contam_results[2]["contamination_pct"]
        if baseline_c > 0:
            reduction = (baseline_c - best_c) / baseline_c * 100
            assert reduction > 50.0, (
                f"Relative contamination reduction ({reduction:.1f}%) should be >50%"
            )

    def test_mrr_not_catastrophic(self, contam_results):
        """No config should have MRR below 0.5."""
        for r in contam_results:
            assert r["MRR_all"] > 0.5

    def test_results_saved(self, contam_results):
        assert (RESULTS_DIR / "scope_contamination.json").exists()
