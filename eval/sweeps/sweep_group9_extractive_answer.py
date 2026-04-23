#!/usr/bin/env python3
"""
Group 9: Extractive Answer Assembly sweep.

Sweeps max_sentences x max_chunks x min_sentence_length x diversity_threshold
(81 permutations). Single index, extractive evaluation.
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
    load_eval_items, evaluate_extractive, write_group_csv,
    get_or_build_index, SWEEP_RESULTS_DIR,
)

GROUP_ID = 9
GROUP_NAME = "extractive_answer"
GROUP_CSV = SWEEP_RESULTS_DIR / "group9_extractive_answer.csv"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L12-v2"

PARAM_GRID = {
    "max_sentences": [3, 5, 7],
    "max_chunks": [1, 2, 3],
    "min_sentence_length": [20, 30, 50],
    "diversity_threshold": [0.005, 0.01, 0.02],
}


def main():
    parser = argparse.ArgumentParser(description="Group 9: Extractive Answer sweep")
    add_sweep_args(parser)
    args = parser.parse_args()

    grid = generate_grid(PARAM_GRID)
    grid = apply_sweep_args(grid, args)

    if args.dry_run:
        print(f"Group 9 — {len(grid)} permutations")
        return

    eval_items = load_eval_items(max_items=getattr(args, 'n_eval_queries', None))
    model = SentenceTransformer(EMBED_MODEL)

    index, meta, n_chunks, idx_time = get_or_build_index(
        model, chunk_size=350, overlap=50,
        embedding_model_name=EMBED_MODEL,
    )

    print(f"Group 9: Extractive Answer — {len(grid)} configs ({n_chunks} chunks, idx {idx_time:.1f}s)")

    for cfg_id, cfg in enumerate(grid):
        print(f"  [{cfg_id+1}/{len(grid)}] sents={cfg['max_sentences']} "
              f"chunks={cfg['max_chunks']} min_len={cfg['min_sentence_length']} "
              f"div={cfg['diversity_threshold']}")

        metrics = evaluate_extractive(
            eval_items, model, index, meta, k=5,
            max_sentences=cfg["max_sentences"],
            max_chunks=cfg["max_chunks"],
            min_sentence_length=cfg["min_sentence_length"],
            diversity_threshold=cfg["diversity_threshold"],
        )
        metrics["time_indexing_s"] = idx_time
        metrics["time_total_s"] = idx_time + metrics.get("time_extractive_s", 0)

        config_out = {
            "max_sentences": cfg["max_sentences"],
            "max_chunks": cfg["max_chunks"],
            "min_sentence_length": cfg["min_sentence_length"],
            "diversity_threshold": cfg["diversity_threshold"],
            "embedding_model": EMBED_MODEL.split("/")[-1],
        }
        write_group_csv(GROUP_ID, GROUP_NAME, cfg_id, config_out, metrics, GROUP_CSV)
        print(f"    faithfulness={metrics.get('faithfulness', 0):.4f}")

    print(f"\nResults: {GROUP_CSV}")


if __name__ == "__main__":
    main()
