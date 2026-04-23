#!/usr/bin/env python3
"""
Group 2: Information Volume Reaching the LLM sweep.

Sweeps chunk_size x k x context_sources x per_source_text_cap x llm_model
(162 permutations). Retrieval + generation evaluation.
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
    load_eval_items, evaluate_retrieval, evaluate_generation,
    write_group_csv, get_or_build_index, SWEEP_RESULTS_DIR,
)

GROUP_ID = 2
GROUP_NAME = "info_volume"
GROUP_CSV = SWEEP_RESULTS_DIR / "group2_info_volume.csv"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L12-v2"

PARAM_GRID = {
    "chunk_size": [200, 350, 500],
    "k": [3, 5, 8],
    "context_sources": [2, 4, 6],
    "per_source_text_cap": [800, 1200, 1600],
    "llm_model": ["llama3.2:3b", "llama3.1:8b"],
}


def main():
    parser = argparse.ArgumentParser(description="Group 2: Information Volume sweep")
    add_sweep_args(parser)
    args = parser.parse_args()

    grid = generate_grid(PARAM_GRID)
    grid = apply_sweep_args(grid, args)

    if args.dry_run:
        print(f"Group 2 — {len(grid)} permutations")
        return

    eval_items = load_eval_items(max_items=getattr(args, 'n_eval_queries', None))
    model = SentenceTransformer(EMBED_MODEL)
    print(f"Group 2: Information Volume — {len(grid)} configs")

    for cfg_id, cfg in enumerate(grid):
        cs = cfg["chunk_size"]
        print(f"  [{cfg_id+1}/{len(grid)}] cs={cs} k={cfg['k']} "
              f"ctx={cfg['context_sources']} cap={cfg['per_source_text_cap']} "
              f"llm={cfg['llm_model']}")

        idx, meta, n_chunks, idx_time = get_or_build_index(
            model, chunk_size=cs, overlap=50,
            embedding_model_name=EMBED_MODEL,
        )

        retr_metrics = evaluate_retrieval(eval_items, model, idx, meta, k=cfg["k"])

        gen_metrics = evaluate_generation(
            eval_items, model, idx, meta,
            llm_model=cfg["llm_model"], k=cfg["k"],
            llm_backend=args.llm_backend, vllm_base_url=args.vllm_url,
            context_sources=cfg["context_sources"],
            per_source_text_cap=cfg["per_source_text_cap"],
        )

        metrics = {**retr_metrics, **gen_metrics}
        metrics["time_indexing_s"] = idx_time
        metrics["time_total_s"] = (idx_time + metrics.get("time_retrieval_s", 0)
                                   + metrics.get("time_generation_s", 0))

        config_out = {
            "chunk_size": cs, "k": cfg["k"],
            "context_sources": cfg["context_sources"],
            "per_source_text_cap": cfg["per_source_text_cap"],
            "llm_model": cfg["llm_model"], "llm_backend": args.llm_backend,
            "n_chunks": n_chunks,
            "embedding_model": EMBED_MODEL.split("/")[-1],
        }
        write_group_csv(GROUP_ID, GROUP_NAME, cfg_id, config_out, metrics, GROUP_CSV)
        print(f"    MRR={metrics['MRR']:.4f} faith={metrics.get('faithfulness', 0):.4f}")

    print(f"\nResults: {GROUP_CSV}")


if __name__ == "__main__":
    main()
