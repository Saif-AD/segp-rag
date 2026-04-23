#!/usr/bin/env python3
"""
Group 4: Heading Bias Calibration sweep.

Sweeps bias_profile x multiplier x embedding_model x normalize
(120 permutations). Re-index per (embedding_model, normalize) pair.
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
    get_or_build_index, BIAS_PROFILES, SWEEP_RESULTS_DIR,
)

GROUP_ID = 4
GROUP_NAME = "heading_bias_calibration"
GROUP_CSV = SWEEP_RESULTS_DIR / "group4_heading_bias.csv"

PARAM_GRID = {
    "bias_profile": list(BIAS_PROFILES.keys()),
    "heading_multiplier": [0.0, 0.5, 1.0, 1.5, 2.0],
    "embedding_model": [
        "sentence-transformers/all-MiniLM-L6-v2",
        "sentence-transformers/all-MiniLM-L12-v2",
        "sentence-transformers/all-mpnet-base-v2",
    ],
    "normalize": [True, False],
}


def main():
    parser = argparse.ArgumentParser(description="Group 4: Heading Bias sweep")
    add_sweep_args(parser)
    args = parser.parse_args()

    grid = generate_grid(PARAM_GRID)
    grid = apply_sweep_args(grid, args)

    if args.dry_run:
        print(f"Group 4 — {len(grid)} permutations")
        return

    eval_items = load_eval_items(max_items=getattr(args, 'n_eval_queries', None))
    print(f"Group 4: Heading Bias Calibration — {len(grid)} configs")

    model_cache = {}

    for cfg_id, cfg in enumerate(grid):
        em = cfg["embedding_model"]
        norm = cfg["normalize"]
        bp = cfg["bias_profile"]
        mult = cfg["heading_multiplier"]
        short_name = em.split("/")[-1]
        print(f"  [{cfg_id+1}/{len(grid)}] {short_name} norm={norm} "
              f"profile={bp} mult={mult}")

        if em not in model_cache:
            model_cache[em] = SentenceTransformer(em)
        model = model_cache[em]

        idx_type = "flat_ip" if norm else "flat_l2"
        index, meta, n_chunks, idx_time = get_or_build_index(
            model, chunk_size=350, overlap=50, normalize=norm,
            index_type=idx_type, embedding_model_name=em,
        )

        bias_cfg = BIAS_PROFILES[bp]
        metrics = evaluate_retrieval(
            eval_items, model, index, meta, k=5,
            use_heading_bias=True,
            heading_multiplier=mult,
            marking_mag=bias_cfg["marking_mag"],
            alloc_mag=bias_cfg["alloc_mag"],
            tech_mag=bias_cfg["tech_mag"],
        )
        metrics["time_indexing_s"] = idx_time
        metrics["time_total_s"] = idx_time + metrics.get("time_retrieval_s", 0)

        config_out = {
            "embedding_model": short_name, "normalize": norm,
            "bias_profile": bp, "heading_multiplier": mult,
            "marking_mag": bias_cfg["marking_mag"],
            "alloc_mag": bias_cfg["alloc_mag"],
            "tech_mag": bias_cfg["tech_mag"],
        }
        write_group_csv(GROUP_ID, GROUP_NAME, cfg_id, config_out, metrics, GROUP_CSV)
        print(f"    MRR={metrics['MRR']:.4f}")

    print(f"\nResults: {GROUP_CSV}")


if __name__ == "__main__":
    main()
