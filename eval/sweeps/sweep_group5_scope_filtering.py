#!/usr/bin/env python3
"""
Group 5: Scope Filtering Chain sweep.

Sweeps use_scope_filter x scope_min_count x wide_fetch_multiplier x k
(90 permutations). Single index, retrieval-only.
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

GROUP_ID = 5
GROUP_NAME = "scope_filtering"
GROUP_CSV = SWEEP_RESULTS_DIR / "group5_scope_filtering.csv"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L12-v2"

PARAM_GRID = {
    "use_scope_filter": [True, False],
    "scope_min_count": [1, 2, 3],
    "wide_fetch_multiplier": [1, 2, 3],
    "k": [1, 3, 5, 8, 10],
}


def main():
    parser = argparse.ArgumentParser(description="Group 5: Scope Filtering sweep")
    add_sweep_args(parser)
    args = parser.parse_args()

    grid = generate_grid(PARAM_GRID)
    grid = apply_sweep_args(grid, args)

    if args.dry_run:
        print(f"Group 5 — {len(grid)} permutations")
        return

    eval_items = load_eval_items(max_items=getattr(args, 'n_eval_queries', None))
    model = SentenceTransformer(EMBED_MODEL)

    index, meta, n_chunks, idx_time = get_or_build_index(
        model, chunk_size=350, overlap=50,
        embedding_model_name=EMBED_MODEL,
    )

    print(f"Group 5: Scope Filtering — {len(grid)} configs ({n_chunks} chunks, idx {idx_time:.1f}s)")

    for cfg_id, cfg in enumerate(grid):
        sf = cfg["use_scope_filter"]
        print(f"  [{cfg_id+1}/{len(grid)}] scope={'ON' if sf else 'OFF'} "
              f"min_count={cfg['scope_min_count']} "
              f"wide_fetch={cfg['wide_fetch_multiplier']}x k={cfg['k']}")

        search_kwargs = {
            "use_scope_filter": sf,
            "scope_min_count": cfg["scope_min_count"] if sf else 2,
            "wide_fetch_multiplier": cfg["wide_fetch_multiplier"],
        }
        metrics = evaluate_retrieval(
            eval_items, model, index, meta, k=cfg["k"], **search_kwargs,
        )
        metrics["time_indexing_s"] = idx_time
        metrics["time_total_s"] = idx_time + metrics.get("time_retrieval_s", 0)

        config_out = {
            "use_scope_filter": sf,
            "scope_min_count": cfg["scope_min_count"],
            "wide_fetch_multiplier": cfg["wide_fetch_multiplier"],
            "k": cfg["k"],
            "embedding_model": EMBED_MODEL.split("/")[-1],
        }
        write_group_csv(GROUP_ID, GROUP_NAME, cfg_id, config_out, metrics, GROUP_CSV)
        print(f"    MRR={metrics['MRR']:.4f} contam={metrics['scope_contamination']:.4f}")

    print(f"\nResults: {GROUP_CSV}")


if __name__ == "__main__":
    main()
