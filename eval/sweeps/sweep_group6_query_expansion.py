#!/usr/bin/env python3
"""
Group 6: Query Expansion Configuration sweep.

Sweeps expansion_variant x embedding_model (12 permutations).
Re-index per embedding_model. Retrieval-only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from sentence_transformers import SentenceTransformer

_SCRIPT_DIR = Path(__file__).resolve().parent
_EVAL_DIR = _SCRIPT_DIR.parent
_PROJECT_ROOT = _EVAL_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))
sys.path.insert(0, str(_PROJECT_ROOT / "tests"))
sys.path.insert(0, str(_EVAL_DIR))

from sweep_helpers import (
    generate_grid, apply_sweep_args, add_sweep_args,
    load_eval_items, evaluate_retrieval, write_group_csv,
    get_or_build_index, EXPANSION_VARIANTS, SWEEP_RESULTS_DIR,
)

GROUP_ID = 6
GROUP_NAME = "query_expansion"
GROUP_CSV = SWEEP_RESULTS_DIR / "group6_query_expansion.csv"

PARAM_GRID = {
    "expansion_variant": list(EXPANSION_VARIANTS.keys()),
    "embedding_model": [
        "sentence-transformers/all-MiniLM-L6-v2",
        "sentence-transformers/all-MiniLM-L12-v2",
        "sentence-transformers/all-mpnet-base-v2",
    ],
}


def main():
    parser = argparse.ArgumentParser(description="Group 6: Query Expansion sweep")
    add_sweep_args(parser)
    args = parser.parse_args()

    grid = generate_grid(PARAM_GRID)
    grid = apply_sweep_args(grid, args)

    if args.dry_run:
        print(f"Group 6 — {len(grid)} permutations")
        return

    eval_items = load_eval_items(max_items=getattr(args, 'n_eval_queries', None))
    print(f"Group 6: Query Expansion — {len(grid)} configs")

    model_cache = {}

    for cfg_id, cfg in enumerate(grid):
        em = cfg["embedding_model"]
        variant = cfg["expansion_variant"]
        short_name = em.split("/")[-1]
        print(f"  [{cfg_id+1}/{len(grid)}] {short_name} expansion={variant}")

        if em not in model_cache:
            model_cache[em] = SentenceTransformer(em)
        model = model_cache[em]

        index, meta, n_chunks, idx_time = get_or_build_index(
            model, chunk_size=350, overlap=50,
            embedding_model_name=em,
        )

        expand_fn = EXPANSION_VARIANTS[variant]
        use_expansion = variant != "none"

        metrics = evaluate_retrieval(
            eval_items, model, index, meta, k=5,
            use_expansion=use_expansion,
            expand_fn=expand_fn if use_expansion else None,
        )
        metrics["time_indexing_s"] = idx_time
        metrics["time_total_s"] = idx_time + metrics.get("time_retrieval_s", 0)

        config_out = {
            "expansion_variant": variant,
            "embedding_model": short_name,
            "use_expansion": use_expansion,
        }
        write_group_csv(GROUP_ID, GROUP_NAME, cfg_id, config_out, metrics, GROUP_CSV)
        print(f"    MRR={metrics['MRR']:.4f}")

    print(f"\nResults: {GROUP_CSV}")


if __name__ == "__main__":
    main()
