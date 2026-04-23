#!/usr/bin/env python3
"""
Group 1: Chunk Geometry sweep.

Sweeps chunk_size x overlap x embedding_model (48 permutations).
Each permutation rebuilds chunks + index. Retrieval-only evaluation.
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
    get_or_build_index, SWEEP_RESULTS_DIR,
)

GROUP_ID = 1
GROUP_NAME = "chunk_geometry"
GROUP_CSV = SWEEP_RESULTS_DIR / "group1_chunk_geometry.csv"

PARAM_GRID = {
    "chunk_size": [150, 250, 350, 500],
    "overlap": [0, 25, 50, 100],
    "embedding_model": [
        "sentence-transformers/all-MiniLM-L6-v2",
        "sentence-transformers/all-MiniLM-L12-v2",
        "sentence-transformers/all-mpnet-base-v2",
    ],
}


def main():
    parser = argparse.ArgumentParser(description="Group 1: Chunk Geometry sweep")
    add_sweep_args(parser)
    args = parser.parse_args()

    grid = generate_grid(PARAM_GRID)
    grid = apply_sweep_args(grid, args)

    if args.dry_run:
        print(f"Group 1 — {len(grid)} permutations")
        return

    eval_items = load_eval_items(max_items=getattr(args, 'n_eval_queries', None))
    print(f"Group 1: Chunk Geometry — {len(grid)} configs, {len(eval_items)} eval items")

    model_cache = {}
    for cfg_id, cfg in enumerate(grid):
        model_name = cfg["embedding_model"]
        short_name = model_name.split("/")[-1]
        print(f"  [{cfg_id+1}/{len(grid)}] chunk_size={cfg['chunk_size']} "
              f"overlap={cfg['overlap']} model={short_name}")

        if model_name not in model_cache:
            model_cache[model_name] = SentenceTransformer(model_name)
        model = model_cache[model_name]

        index, meta, n_chunks, idx_time = get_or_build_index(
            model, chunk_size=cfg["chunk_size"], overlap=cfg["overlap"],
            embedding_model_name=model_name,
        )

        metrics = evaluate_retrieval(eval_items, model, index, meta, k=5)
        metrics["time_indexing_s"] = idx_time
        metrics["time_total_s"] = idx_time + metrics.get("time_retrieval_s", 0)

        config_out = {
            "chunk_size": cfg["chunk_size"],
            "overlap": min(cfg["overlap"], cfg["chunk_size"] - 1),
            "embedding_model": short_name,
            "n_chunks": n_chunks,
        }
        write_group_csv(GROUP_ID, GROUP_NAME, cfg_id, config_out, metrics, GROUP_CSV)
        print(f"    MRR={metrics['MRR']:.4f} Hit@1={metrics['Hit_1']:.4f} "
              f"idx={idx_time:.1f}s")

    print(f"\nResults: {GROUP_CSV}")


if __name__ == "__main__":
    main()
