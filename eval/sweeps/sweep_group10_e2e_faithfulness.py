#!/usr/bin/env python3
"""
Group 10: End-to-End Faithfulness Pipeline sweep.

Sweeps chunk_size x k x use_scope_filter x context_sources x llm_model
(108 permutations). Retrieval + generation evaluation.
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
    run_sweep_with_multi_gpu_subprocesses,
)

GROUP_ID = 10
GROUP_NAME = "e2e_faithfulness"
GROUP_CSV = SWEEP_RESULTS_DIR / "group10_e2e_faithfulness.csv"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L12-v2"

PARAM_GRID = {
    "chunk_size": [200, 350, 500],
    "k": [3, 5, 8],
    "use_scope_filter": [True, False],
    "context_sources": [2, 4, 6],
    "llm_model": ["llama3.2:3b", "llama3.1:8b"],
}


def main():
    parser = argparse.ArgumentParser(description="Group 10: E2E Faithfulness sweep")
    add_sweep_args(parser)
    args = parser.parse_args()

    grid = generate_grid(PARAM_GRID)
    grid = apply_sweep_args(grid, args)

    if args.dry_run:
        print(f"Group 10 — {len(grid)} permutations")
        return

    run_sweep_with_multi_gpu_subprocesses(Path(__file__))

    eval_items = load_eval_items(max_items=getattr(args, 'n_eval_queries', None))
    # Some GPU nodes (e.g. Tesla P100 sm_60) may not have kernels compatible with
    # the PyTorch CUDA build in this env. If so, force SentenceTransformer
    # embeddings onto CPU to avoid "no kernel image" runtime crashes.
    device = None
    try:
        import torch
        if torch.cuda.is_available():
            major, _minor = torch.cuda.get_device_capability(0)
            if major < 7:
                device = "cpu"
    except Exception:
        device = "cpu"
    model = SentenceTransformer(EMBED_MODEL, device=device) if device else SentenceTransformer(EMBED_MODEL)
    print(f"Group 10: E2E Faithfulness — {len(grid)} configs")

    for j, cfg in enumerate(grid):
        sweep_gid = cfg.pop("_sweep_global_idx")
        cs = cfg["chunk_size"]
        print(f"  [{j+1}/{len(grid)}] id={sweep_gid} cs={cs} k={cfg['k']} "
              f"scope={'ON' if cfg['use_scope_filter'] else 'OFF'} "
              f"ctx={cfg['context_sources']} llm={cfg['llm_model']}")

        idx, meta, n_chunks, idx_time = get_or_build_index(
            model, chunk_size=cs, overlap=50,
            embedding_model_name=EMBED_MODEL,
        )

        search_kwargs = {"use_scope_filter": cfg["use_scope_filter"]}

        retr_metrics = evaluate_retrieval(
            eval_items, model, idx, meta, k=cfg["k"], **search_kwargs,
        )
        gen_metrics = evaluate_generation(
            eval_items, model, idx, meta,
            llm_model=cfg["llm_model"], k=cfg["k"],
            llm_backend=args.llm_backend, vllm_base_url=args.vllm_url,
            context_sources=cfg["context_sources"],
            **search_kwargs,
        )

        metrics = {**retr_metrics, **gen_metrics}
        metrics["time_indexing_s"] = idx_time
        metrics["time_total_s"] = (idx_time + metrics.get("time_retrieval_s", 0)
                                   + metrics.get("time_generation_s", 0))

        config_out = {
            "chunk_size": cs, "k": cfg["k"],
            "use_scope_filter": cfg["use_scope_filter"],
            "context_sources": cfg["context_sources"],
            "llm_model": cfg["llm_model"], "llm_backend": args.llm_backend,
            "n_chunks": n_chunks,
            "embedding_model": EMBED_MODEL.split("/")[-1],
        }
        write_group_csv(GROUP_ID, GROUP_NAME, sweep_gid, config_out, metrics, GROUP_CSV)
        print(f"    MRR={metrics['MRR']:.4f} faith={metrics.get('faithfulness', 0):.4f}")

    print(f"\nResults: {GROUP_CSV}")


if __name__ == "__main__":
    main()
