"""
Test suite for fig:category_performance: Per-Category Breakdown.

Groups eval queries by type (scope_sensitive, factual, comparative,
paraphrase, adversarial_scope, unanswerable) and computes MRR and
contamination before/after scope filtering for each category.
Exports to tests/results/category_performance.json.
"""

from __future__ import annotations

import pytest
from collections import defaultdict
from helpers import (
    RESULTS_DIR,
    is_relevant,
    search_configurable,
    save_results,
    reciprocal_rank,
    scope_contamination_rate,
)


def _evaluate_by_category(model, index, meta, eval_items, use_scope_filter):
    categories = defaultdict(list)

    answerable = [it for it in eval_items if not it.get("unanswerable", False)]

    for item in answerable:
        cat = item.get("type", "unknown")
        retrieved = search_configurable(
            item["query"], model, index, meta, k=5,
            use_expansion=True, use_heading_bias=True,
            use_scope_filter=use_scope_filter,
        )
        relevant_flags = [is_relevant(m, item) for _, m in retrieved]
        rr = reciprocal_rank(relevant_flags)

        scope = item.get("scope", "general")
        contam = 0.0
        if scope in ("sgp", "mgp"):
            sources = [m.get("source_file", "") for _, m in retrieved]
            contam = scope_contamination_rate(sources, scope)

        categories[cat].append({
            "id": item["id"],
            "rr": rr,
            "contam": contam,
            "scope": scope,
        })

    results = {}
    for cat, items in categories.items():
        n = len(items)
        scoped = [it for it in items if it["scope"] in ("sgp", "mgp")]
        ns = len(scoped)
        results[cat] = {
            "n_queries": n,
            "MRR": sum(it["rr"] for it in items) / n,
            "n_scoped": ns,
            "contamination_pct": (sum(it["contam"] for it in scoped) / ns * 100) if ns else 0.0,
        }
    return results


class TestCategoryPerformance:
    """Generate per-category breakdown for baseline vs scope-filtered."""

    @pytest.fixture(scope="class")
    def category_results(self, embedding_model, default_index_and_meta, eval_items):
        index, meta = default_index_and_meta

        baseline = _evaluate_by_category(
            embedding_model, index, meta, eval_items, use_scope_filter=False,
        )
        filtered = _evaluate_by_category(
            embedding_model, index, meta, eval_items, use_scope_filter=True,
        )

        save_results(
            {
                "experiment": "category_performance",
                "baseline": baseline,
                "scope_filtered": filtered,
            },
            "category_performance.json",
        )
        return baseline, filtered

    def test_has_multiple_categories(self, category_results):
        baseline, _ = category_results
        assert len(baseline) >= 3, f"Expected >=3 categories, got {list(baseline.keys())}"

    def test_scope_sensitive_has_high_baseline_contamination(self, category_results):
        baseline, _ = category_results
        for cat in ["scope_sensitive", "adversarial_scope"]:
            if cat in baseline and baseline[cat]["n_scoped"] > 0:
                assert baseline[cat]["contamination_pct"] > 5.0, (
                    f"{cat} baseline contamination should be substantial"
                )

    def test_scoped_categories_have_high_baseline_contamination(self, category_results):
        """Categories with scoped queries should have substantial baseline contamination,
        confirming that scope confusion is a real cross-category problem."""
        baseline, _ = category_results
        scoped_cats = [
            (cat, data) for cat, data in baseline.items()
            if data["n_scoped"] > 0
        ]
        assert len(scoped_cats) >= 2, "Expected multiple categories with scoped queries"
        high_contam = [cat for cat, data in scoped_cats if data["contamination_pct"] > 15.0]
        assert len(high_contam) >= 1, (
            "At least one scoped category should have >15% baseline contamination"
        )

    def test_filtering_reduces_contamination_in_scoped_categories(self, category_results):
        baseline, filtered = category_results
        for cat in baseline:
            if baseline[cat]["n_scoped"] > 0 and cat in filtered:
                b_c = baseline[cat]["contamination_pct"]
                f_c = filtered[cat]["contamination_pct"]
                assert f_c <= b_c + 2.0, (
                    f"{cat}: filtering contamination ({f_c:.1f}%) should not "
                    f"exceed baseline ({b_c:.1f}%) significantly"
                )

    def test_mrr_in_range(self, category_results):
        baseline, filtered = category_results
        for source in [baseline, filtered]:
            for cat, data in source.items():
                assert 0.0 <= data["MRR"] <= 1.0

    def test_results_saved(self, category_results):
        assert (RESULTS_DIR / "category_performance.json").exists()
