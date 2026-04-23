#!/usr/bin/env python3
"""
Group 3: Retrieval Enhancement Stack sweep.

Sweeps use_expansion x use_heading_bias x use_scope_filter x k
(40 permutations). Single index, retrieval-only.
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

GROUP_ID = 3
GROUP_NAME = "enhancement_stack"
GROUP_CSV = SWEEP_RESULTS_DIR / "group3_enhancement_stack.csv"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L12-v2"

PARAM_GRID = {
    "use_expansion": [True, False],
    "use_heading_bias": [True, False],
    "use_scope_filter": [True, False],
    "k": [1, 3, 5, 8, 10],
}


def main():
    parser = argparse.ArgumentParser(description="Group 3: Enhancement Stack sweep")
    add_sweep_args(parser)
    args = parser.parse_args()

    grid = generate_grid(PARAM_GRID)
    grid = apply_sweep_args(grid, args)

    if args.dry_run:
        print(f"Group 3 — {len(grid)} permutations")
        return

    eval_items = load_eval_items(max_items=getattr(args, 'n_eval_queries', None))
    model = SentenceTransformer(EMBED_MODEL)

    index, meta, n_chunks, idx_time = get_or_build_index(
        model, chunk_size=350, overlap=50,
        embedding_model_name=EMBED_MODEL,
    )

    print(f"Group 3: Enhancement Stack — {len(grid)} configs ({n_chunks} chunks, idx {idx_time:.1f}s)")

    for cfg_id, cfg in enumerate(grid):
        label = (f"exp={'ON' if cfg['use_expansion'] else 'OFF'} "
                 f"bias={'ON' if cfg['use_heading_bias'] else 'OFF'} "
                 f"scope={'ON' if cfg['use_scope_filter'] else 'OFF'} "
                 f"k={cfg['k']}")
        print(f"  [{cfg_id+1}/{len(grid)}] {label}")

        metrics = evaluate_retrieval(
            eval_items, model, index, meta, k=cfg["k"],
            use_expansion=cfg["use_expansion"],
            use_heading_bias=cfg["use_heading_bias"],
            use_scope_filter=cfg["use_scope_filter"],
        )
        metrics["time_indexing_s"] = idx_time
        metrics["time_total_s"] = idx_time + metrics.get("time_retrieval_s", 0)

        config_out = {
            "use_expansion": cfg["use_expansion"],
            "use_heading_bias": cfg["use_heading_bias"],
            "use_scope_filter": cfg["use_scope_filter"],
            "k": cfg["k"],
            "embedding_model": EMBED_MODEL.split("/")[-1],
        }
        write_group_csv(GROUP_ID, GROUP_NAME, cfg_id, config_out, metrics, GROUP_CSV)
        print(f"    MRR={metrics['MRR']:.4f} contam={metrics['scope_contamination']:.4f}")

    print(f"\nResults: {GROUP_CSV}")


if __name__ == "__main__":
    main()
