"""
Test suite for fig:ablation_panels panel (a): Chunk Size Ablation.

Varies chunk_size ∈ {150, 200, 250, 300, 350, 500} with overlap=50,
rebuilds index for each, and evaluates MRR, MAP, Recall@5, P@5,
NDCG@5, and scope contamination.
Exports to tests/results/chunk_size_ablation.json.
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
    precision_at_k,
    recall_at_k,
    average_precision,
    ndcg_at_k,
    scope_contamination_rate,
)


CHUNK_SIZES = [150, 200, 250, 300, 350, 500]
OVERLAP = 50
K = 5


def _evaluate_chunk_size(cs, model, eval_items):
    ov = min(OVERLAP, cs - 1)
    chunks = build_chunks(SECTIONS_JSONL, cs, ov)
    index, meta = build_faiss_index(chunks, model)

    answerable = [it for it in eval_items if not it.get("unanswerable", False)]
    rr_scores, ap_scores, recall_scores, prec_scores, ndcg_scores = [], [], [], [], []
    contam_scores = []
    n_scoped = 0

    for item in answerable:
        retrieved = search_configurable(
            item["query"], model, index, meta, k=K,
            use_expansion=True, use_heading_bias=True, use_scope_filter=True,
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

        rr_scores.append(reciprocal_rank(relevant_flags))
        ap_scores.append(average_precision(relevant_flags))
        recall_scores.append(recall_at_k(relevant_flags, K, total_relevant))
        prec_scores.append(precision_at_k(relevant_flags, K))
        ndcg_scores.append(ndcg_at_k(graded, K))

        scope = item.get("scope", "general")
        if scope in ("sgp", "mgp"):
            n_scoped += 1
            sources = [m.get("source_file", "") for _, m in retrieved]
            contam_scores.append(scope_contamination_rate(sources, scope))

    n = len(answerable)
    mean_contam = (sum(contam_scores) / n_scoped * 100) if n_scoped else 0.0

    return {
        "chunk_size": cs,
        "overlap": ov,
        "n_chunks": len(chunks),
        "n_queries": n,
        "MRR": sum(rr_scores) / n,
        "MAP": sum(ap_scores) / n,
        "Recall@5": sum(recall_scores) / n,
        "P@5": sum(prec_scores) / n,
        "NDCG@5": sum(ndcg_scores) / n,
        "contamination_pct": mean_contam,
        "n_scoped": n_scoped,
    }


class TestChunkSizeAblation:
    """Generate real data for the chunk size ablation figure."""

    @pytest.fixture(scope="class")
    def ablation_results(self, embedding_model, eval_items):
        results = []
        for cs in CHUNK_SIZES:
            results.append(_evaluate_chunk_size(cs, embedding_model, eval_items))
        save_results(
            {"experiment": "chunk_size_ablation", "results": results},
            "chunk_size_ablation.json",
        )
        return results

    def test_all_sizes_evaluated(self, ablation_results):
        assert len(ablation_results) == len(CHUNK_SIZES)

    def test_chunk_count_decreases_with_size(self, ablation_results):
        """Larger chunks mean fewer total chunks."""
        counts = [r["n_chunks"] for r in ablation_results]
        for i in range(1, len(counts)):
            assert counts[i] <= counts[i - 1]

    def test_350_is_competitive(self, ablation_results):
        """chunk_size=350 should be within 10% of peak MRR.
        With a diverse benchmark spanning short FAQ sections and long policy
        sections, no single chunk size dominates; 350 balances MRR and Recall."""
        mrrs = {r["chunk_size"]: r["MRR"] for r in ablation_results}
        best_mrr = max(mrrs.values())
        assert mrrs[350] >= best_mrr * 0.90, (
            f"chunk_size=350 MRR ({mrrs[350]:.3f}) is more than 10% below "
            f"best ({best_mrr:.3f} at size={max(mrrs, key=mrrs.get)})"
        )

    def test_350_has_good_recall(self, ablation_results):
        """chunk_size=350 should have competitive Recall@5.
        Larger chunks capture more context per chunk, so 350 should
        outperform 150 on recall even if MRR patterns differ."""
        recalls = {r["chunk_size"]: r["Recall@5"] for r in ablation_results}
        assert recalls[350] > recalls[150], (
            f"350 Recall@5 ({recalls[350]:.3f}) should exceed "
            f"150 ({recalls[150]:.3f})"
        )

    def test_no_single_size_dominates_all_metrics(self, ablation_results):
        """The chunk size that maximises MRR should not also maximise Recall@5,
        confirming the MRR-Recall trade-off that motivates choosing 350."""
        mrrs = {r["chunk_size"]: r["MRR"] for r in ablation_results}
        recalls = {r["chunk_size"]: r["Recall@5"] for r in ablation_results}
        best_mrr_size = max(mrrs, key=mrrs.get)
        best_recall_size = max(recalls, key=recalls.get)
        assert best_mrr_size != best_recall_size or len(set(mrrs.values())) <= 2, (
            f"Best MRR at size={best_mrr_size}, best Recall@5 at "
            f"size={best_recall_size} — expected trade-off"
        )

    def test_metrics_in_range(self, ablation_results):
        for r in ablation_results:
            assert 0.0 <= r["MRR"] <= 1.0
            assert 0.0 <= r["Recall@5"] <= 1.0
            assert 0.0 <= r["P@5"] <= 1.0
            assert 0.0 <= r["NDCG@5"] <= 1.0

    def test_results_saved(self, ablation_results):
        assert (RESULTS_DIR / "chunk_size_ablation.json").exists()
