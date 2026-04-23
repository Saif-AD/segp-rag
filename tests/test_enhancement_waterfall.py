"""
Test suite for Figure 3: Enhancement Cumulative Waterfall.

Evaluates four cumulative configurations:
  1. Baseline Dense (no enhancements)
  2. + Query Expansion
  3. + Query Expansion + Heading Bias
  4. + Query Expansion + Heading Bias + Scope Filtering

For each, collects MRR and scope contamination (%).
Exports real results to tests/results/enhancement_waterfall.json.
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
    {"label": "Baseline Dense",       "expansion": False, "bias": False, "scope": False},
    {"label": "+ Query Expansion",     "expansion": True,  "bias": False, "scope": False},
    {"label": "+ Heading Bias",        "expansion": True,  "bias": True,  "scope": False},
    {"label": "+ Scope Filtering",     "expansion": True,  "bias": True,  "scope": True},
]


def _evaluate_config(cfg, model, index, meta, eval_items):
    answerable = [it for it in eval_items if not it.get("unanswerable", False)]
    rr_scores = []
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
        rr_scores.append(reciprocal_rank(relevant_flags))

        scope = item.get("scope", "general")
        if scope in ("sgp", "mgp"):
            n_scoped += 1
            sources = [m.get("source_file", "") for _, m in retrieved]
            contam_scores.append(scope_contamination_rate(sources, scope))

    n = len(answerable)
    mean_contam = (sum(contam_scores) / n_scoped * 100) if n_scoped else 0.0

    return {
        "label": cfg["label"],
        "expansion": cfg["expansion"],
        "heading_bias": cfg["bias"],
        "scope_filter": cfg["scope"],
        "MRR": sum(rr_scores) / n,
        "contamination_pct": mean_contam,
        "n_queries": n,
        "n_scoped": n_scoped,
        "per_query_rr": rr_scores,
        "per_query_contam": contam_scores,
    }


class TestEnhancementWaterfall:
    """Generate real data for the enhancement waterfall figure."""

    @pytest.fixture(scope="class")
    def waterfall_results(self, embedding_model, default_index_and_meta, eval_items):
        index, meta = default_index_and_meta
        results = []
        for cfg in CONFIGS:
            results.append(
                _evaluate_config(cfg, embedding_model, index, meta, eval_items)
            )
        save_results(
            {"experiment": "enhancement_waterfall", "results": results},
            "enhancement_waterfall.json",
        )
        return results

    def test_all_configs_evaluated(self, waterfall_results):
        assert len(waterfall_results) == len(CONFIGS)

    def test_baseline_has_no_enhancements(self, waterfall_results):
        baseline = waterfall_results[0]
        assert not baseline["expansion"]
        assert not baseline["heading_bias"]
        assert not baseline["scope_filter"]

    def test_mrr_is_reasonable(self, waterfall_results):
        for r in waterfall_results:
            assert 0.0 <= r["MRR"] <= 1.0
            assert r["MRR"] > 0.1

    def test_scope_filtering_reduces_contamination(self, waterfall_results):
        """Scope filtering (config 4) should have lower contamination than baseline."""
        baseline_contam = waterfall_results[0]["contamination_pct"]
        filtered_contam = waterfall_results[3]["contamination_pct"]
        assert filtered_contam <= baseline_contam, (
            f"Scope filtering contamination ({filtered_contam:.1f}%) should be <= "
            f"baseline ({baseline_contam:.1f}%)"
        )

    def test_cumulative_order(self, waterfall_results):
        """Each config should have the previous config's features plus one more."""
        assert not waterfall_results[0]["expansion"]
        assert waterfall_results[1]["expansion"]
        assert not waterfall_results[1]["heading_bias"]
        assert waterfall_results[2]["heading_bias"]
        assert not waterfall_results[2]["scope_filter"]
        assert waterfall_results[3]["scope_filter"]

    def test_results_saved(self, waterfall_results):
        assert (RESULTS_DIR / "enhancement_waterfall.json").exists()
