#!/usr/bin/env python3
"""
Group 8: LLM Generation Quality sweep.

Sweeps llm_model x prompt_variant x max_retries x context_sources
(96 permutations). Single index, full generation evaluation.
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
    load_eval_items, evaluate_generation, write_group_csv,
    get_or_build_index, SWEEP_RESULTS_DIR,
    run_sweep_with_multi_gpu_subprocesses,
)

GROUP_ID = 8
GROUP_NAME = "llm_generation"
GROUP_CSV = SWEEP_RESULTS_DIR / "group8_llm_generation.csv"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L12-v2"

PARAM_GRID = {
    "llm_model": ["llama3.2:3b", "llama3.1:8b", "gemma2:9b", "mistral:7b"],
    "prompt_variant": ["standard", "minimal"],
    "max_retries": [0, 1, 2],
    "context_sources": [2, 3, 4, 5],
}


def main():
    parser = argparse.ArgumentParser(description="Group 8: LLM Generation sweep")
    add_sweep_args(parser)
    args = parser.parse_args()

    grid = generate_grid(PARAM_GRID)
    grid = apply_sweep_args(grid, args)

    if args.dry_run:
        print(f"Group 8 — {len(grid)} permutations")
        return

    # One subprocess per visible GPU (Slurm --gres); each pins CUDA_VISIBLE_DEVICES.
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

    index, meta, n_chunks, idx_time = get_or_build_index(
        model, chunk_size=350, overlap=50,
        embedding_model_name=EMBED_MODEL,
    )

    print(f"Group 8: LLM Generation Quality — {len(grid)} configs ({n_chunks} chunks, idx {idx_time:.1f}s)")

    for j, cfg in enumerate(grid):
        sweep_gid = cfg.pop("_sweep_global_idx")
        print(f"  [{j+1}/{len(grid)}] id={sweep_gid} llm={cfg['llm_model']} "
              f"prompt={cfg['prompt_variant']} retries={cfg['max_retries']} "
              f"ctx={cfg['context_sources']}")

        gen_metrics = evaluate_generation(
            eval_items, model, index, meta,
            llm_model=cfg["llm_model"],
            llm_backend=args.llm_backend, vllm_base_url=args.vllm_url,
            k=5,
            context_sources=cfg["context_sources"],
            prompt_variant=cfg["prompt_variant"],
            max_retries=cfg["max_retries"],
        )
        gen_metrics["time_indexing_s"] = idx_time
        gen_metrics["time_total_s"] = idx_time + gen_metrics.get("time_generation_s", 0)

        config_out = {
            "llm_model": cfg["llm_model"],
            "llm_backend": args.llm_backend,
            "prompt_variant": cfg["prompt_variant"],
            "max_retries": cfg["max_retries"],
            "context_sources": cfg["context_sources"],
            "embedding_model": EMBED_MODEL.split("/")[-1],
        }
        write_group_csv(GROUP_ID, GROUP_NAME, sweep_gid, config_out, gen_metrics, GROUP_CSV)
        print(f"    faith={gen_metrics.get('faithfulness', 0):.4f} "
              f"wf={gen_metrics.get('well_formedness', 0):.4f}")

    print(f"\nResults: {GROUP_CSV}")


if __name__ == "__main__":
    main()
