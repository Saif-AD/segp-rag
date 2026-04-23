"""
Test suite for Figure 7: Similarity Score Distributions.

For each eval query, retrieves top chunks and records cosine similarity
scores, labelling each chunk as relevant, irrelevant, or wrong-scope
(contaminant). Exports real score distributions for histogram plotting.
Exports to tests/results/similarity_distributions.json.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pytest

from helpers import (
    RESULTS_DIR,
    is_relevant,
    detect_scope,
    save_results,
)


K_WIDE = 20  # retrieve more to capture distribution tails


def _classify_chunk(meta_entry: Dict, item: Dict) -> str:
    """
    Classify a retrieved chunk as 'relevant', 'wrong_scope', or 'irrelevant'.
    """
    if is_relevant(meta_entry, item):
        return "relevant"

    scope = item.get("scope", "general")
    if scope in ("sgp", "mgp"):
        src = meta_entry.get("source_file", "").lower()
        chapter = meta_entry.get("chapter", "").lower()
        if scope == "sgp" and ("major_group_project" in src or "major group project" in chapter):
            return "wrong_scope"
        if scope == "mgp" and ("small_group_project" in src or "small group project" in chapter):
            return "wrong_scope"

    return "irrelevant"


def _collect_similarity_scores(model, index, meta, eval_items):
    """Collect cosine similarity scores with labels for each eval query."""
    answerable = [it for it in eval_items if not it.get("unanswerable", False)]

    all_scores: Dict[str, List[float]] = {
        "relevant": [],
        "irrelevant": [],
        "wrong_scope": [],
    }
    per_query = []

    for item in answerable:
        q_emb = model.encode(item["query"], normalize_embeddings=True).astype("float32")
        D, I = index.search(np.expand_dims(q_emb, axis=0), k=K_WIDE)

        query_scores = {"relevant": [], "irrelevant": [], "wrong_scope": []}
        for score, idx in zip(D[0], I[0]):
            idx = int(idx)
            score = float(score)
            m = meta[idx]
            label = _classify_chunk(m, item)
            all_scores[label].append(score)
            query_scores[label].append(score)

        per_query.append({
            "id": item["id"],
            "query": item["query"],
            "scope": item.get("scope", "general"),
            "n_relevant": len(query_scores["relevant"]),
            "n_irrelevant": len(query_scores["irrelevant"]),
            "n_wrong_scope": len(query_scores["wrong_scope"]),
        })

    return all_scores, per_query


class TestSimilarityDistributions:
    """Generate real data for the similarity score distribution figure."""

    @pytest.fixture(scope="class")
    def distribution_data(self, embedding_model, default_index_and_meta, eval_items):
        index, meta = default_index_and_meta
        all_scores, per_query = _collect_similarity_scores(
            embedding_model, index, meta, eval_items
        )

        def _stats(vals):
            if not vals:
                return {"mean": 0.0, "std": 0.0, "n": 0, "min": 0.0, "max": 0.0}
            arr = np.array(vals)
            return {
                "mean": float(arr.mean()),
                "std": float(arr.std()),
                "n": len(vals),
                "min": float(arr.min()),
                "max": float(arr.max()),
            }

        summary = {
            "relevant": _stats(all_scores["relevant"]),
            "irrelevant": _stats(all_scores["irrelevant"]),
            "wrong_scope": _stats(all_scores["wrong_scope"]),
        }

        save_results(
            {
                "experiment": "similarity_distributions",
                "summary": summary,
                "scores": {
                    "relevant": all_scores["relevant"],
                    "irrelevant": all_scores["irrelevant"],
                    "wrong_scope": all_scores["wrong_scope"],
                },
                "per_query": per_query,
            },
            "similarity_distributions.json",
        )
        return all_scores, summary, per_query

    def test_has_relevant_scores(self, distribution_data):
        all_scores, _, _ = distribution_data
        assert len(all_scores["relevant"]) > 0, "No relevant chunks found in any query"

    def test_has_irrelevant_scores(self, distribution_data):
        all_scores, _, _ = distribution_data
        assert len(all_scores["irrelevant"]) > 0

    def test_relevant_scores_higher_than_irrelevant(self, distribution_data):
        """Relevant chunks should have higher mean similarity than irrelevant."""
        _, summary, _ = distribution_data
        if summary["relevant"]["n"] > 0 and summary["irrelevant"]["n"] > 0:
            assert summary["relevant"]["mean"] > summary["irrelevant"]["mean"], (
                f"Relevant mean ({summary['relevant']['mean']:.3f}) should be > "
                f"irrelevant mean ({summary['irrelevant']['mean']:.3f})"
            )

    def test_wrong_scope_overlap_with_relevant(self, distribution_data):
        """Wrong-scope chunks should overlap with relevant chunks in similarity
        (this is the contamination risk the figure illustrates)."""
        _, summary, _ = distribution_data
        if summary["wrong_scope"]["n"] > 5:
            ws_mean = summary["wrong_scope"]["mean"]
            rel_mean = summary["relevant"]["mean"]
            irr_mean = summary["irrelevant"]["mean"]
            # Wrong-scope should be between irrelevant and relevant
            assert ws_mean > irr_mean - 0.1, (
                "Wrong-scope scores unexpectedly lower than irrelevant"
            )

    def test_scores_are_cosine_range(self, distribution_data):
        """All scores should be valid cosine similarities (roughly -1 to 1,
        but since normalized, typically 0 to 1)."""
        all_scores, _, _ = distribution_data
        for label, scores in all_scores.items():
            for s in scores:
                assert -0.1 <= s <= 1.1, f"{label} score {s} out of cosine range"

    def test_per_query_data_complete(self, distribution_data):
        _, _, per_query = distribution_data
        assert len(per_query) > 0
        for pq in per_query:
            assert "id" in pq
            assert "n_relevant" in pq

    def test_results_saved(self, distribution_data):
        assert (RESULTS_DIR / "similarity_distributions.json").exists()
