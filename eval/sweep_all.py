#!/usr/bin/env python3
"""
Master runner: execute all group sweeps sequentially and merge results.

This is the simple, single-machine alternative to sweep_dispatch.py.
For multi-GPU parallelism, use sweep_dispatch.py instead.

Usage:
    python eval/sweep_all.py                    # run all groups
    python eval/sweep_all.py --groups 1,3,5     # specific groups
    python eval/sweep_all.py --merge-only       # just merge existing CSVs
    python eval/sweep_all.py --best             # print best config per group
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

_EVAL_DIR = Path(__file__).resolve().parent
_SWEEPS_DIR = _EVAL_DIR / "sweeps"
SWEEP_RESULTS_DIR = _EVAL_DIR / "sweep_results"
GLOBAL_CSV = SWEEP_RESULTS_DIR / "global_sweep_results.csv"

GROUP_SCRIPTS = {
    1:  "sweep_group1_chunk_geometry.py",
    2:  "sweep_group2_info_volume.py",
    3:  "sweep_group3_enhancement_stack.py",
    4:  "sweep_group4_heading_bias.py",
    5:  "sweep_group5_scope_filtering.py",
    6:  "sweep_group6_query_expansion.py",
    7:  "sweep_group7_vector_space.py",
    8:  "sweep_group8_llm_generation.py",
    9:  "sweep_group9_extractive_answer.py",
    10: "sweep_group10_e2e_faithfulness.py",
}

GROUP_NAMES = {
    1: "Chunk Geometry",         2: "Information Volume",
    3: "Enhancement Stack",      4: "Heading Bias Calibration",
    5: "Scope Filtering Chain",  6: "Query Expansion Config",
    7: "Vector Space Foundation", 8: "LLM Generation Quality",
    9: "Extractive Answer",      10: "E2E Faithfulness",
}


def run_group(group_id: int, extra_args: List[str]) -> bool:
    """Run a single group sweep script. Returns True on success."""
    script = _SWEEPS_DIR / GROUP_SCRIPTS[group_id]
    if not script.exists():
        print(f"  Script not found: {script}")
        return False

    cmd = [sys.executable, str(script)] + extra_args
    print(f"\n{'='*70}")
    print(f"  Running Group {group_id}: {GROUP_NAMES[group_id]}")
    print(f"  Command: {' '.join(cmd)}")
    print(f"{'='*70}\n")

    t0 = time.perf_counter()
    proc = subprocess.run(cmd)
    elapsed = time.perf_counter() - t0

    status = "OK" if proc.returncode == 0 else f"FAILED (rc={proc.returncode})"
    print(f"\n  Group {group_id} {status} in {elapsed:.0f}s ({elapsed/60:.1f}m)")
    return proc.returncode == 0


def print_best_per_group():
    """Read global CSV and print the best config (by MRR) for each group."""
    if not GLOBAL_CSV.exists():
        print("Global CSV not found. Run sweeps first.")
        return

    groups: Dict[int, list] = {}
    with open(GLOBAL_CSV, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                gid = int(row.get("group_id", 0))
            except (ValueError, TypeError):
                continue
            if gid not in groups:
                groups[gid] = []
            groups[gid].append(row)

    print(f"\n{'='*70}")
    print("  BEST CONFIGURATION PER GROUP (by MRR)")
    print(f"{'='*70}")

    for gid in sorted(groups.keys()):
        rows = groups[gid]
        # Find best by MRR (or faithfulness for generation-only groups)
        metric_key = "MRR" if any(r.get("MRR") for r in rows) else "faithfulness"

        best = None
        best_val = -1.0
        for row in rows:
            try:
                val = float(row.get(metric_key, 0) or 0)
            except (ValueError, TypeError):
                continue
            if val > best_val:
                best_val = val
                best = row

        if best is None:
            continue

        name = GROUP_NAMES.get(gid, "?")
        print(f"\n  Group {gid}: {name}")
        print(f"  Best {metric_key}: {best_val:.4f}")
        print(f"  Config ID: {best.get('config_id', '?')}")

        # Print non-empty params
        skip = {"group_id", "group_name", "config_id", "timestamp"}
        skip.update({"MRR", "MAP", "NDCG_5", "Hit_1", "Hit_3", "Hit_5",
                      "P_5", "R_5", "scope_contamination", "scope_precision",
                      "faithfulness", "citation_precision", "citation_recall",
                      "citation_density", "uncited_rate", "well_formedness",
                      "refusal_accuracy", "time_indexing_s", "time_retrieval_s",
                      "time_generation_s", "time_extractive_s", "time_total_s",
                      "time_per_query_retrieval_ms", "time_per_query_generation_ms"})
        params = {k: v for k, v in best.items() if k not in skip and v}
        if params:
            print(f"  Params: {params}")

        # Print key metrics
        metric_strs = []
        for m in ["MRR", "MAP", "Hit_1", "scope_contamination",
                   "faithfulness", "citation_precision", "time_total_s"]:
            v = best.get(m, "")
            if v:
                try:
                    metric_strs.append(f"{m}={float(v):.4f}")
                except ValueError:
                    pass
        if metric_strs:
            print(f"  Metrics: {', '.join(metric_strs)}")

    total_rows = sum(len(rows) for rows in groups.values())
    print(f"\n  Total configurations evaluated: {total_rows}")


def main():
    parser = argparse.ArgumentParser(description="Master sweep runner")
    parser.add_argument("--groups", type=str, default="all",
                        help="Comma-separated group IDs or 'all'")
    parser.add_argument("--subset", type=int, default=None,
                        help="Pass --subset N to each script")
    parser.add_argument("--llm-backend", choices=["ollama", "vllm"], default="ollama",
                        help="LLM inference backend passed to generation sweeps (default: ollama)")
    parser.add_argument("--vllm-url", type=str, default="http://localhost:8000/v1",
                        help="vLLM OpenAI-compatible API base URL (default: http://localhost:8000/v1)")
    parser.add_argument("--n-eval-queries", type=int, default=None,
                        help="Use first N eval items per config (default: all). Quick runs.")
    parser.add_argument("--merge-only", action="store_true",
                        help="Skip execution, just show results")
    parser.add_argument("--best", action="store_true",
                        help="Print best config per group from existing results")
    args = parser.parse_args()

    if args.best or args.merge_only:
        print_best_per_group()
        return

    if args.groups == "all":
        group_ids = sorted(GROUP_SCRIPTS.keys())
    else:
        group_ids = [int(x.strip()) for x in args.groups.split(",")]

    extra_args = []
    if args.subset is not None:
        extra_args += ["--subset", str(args.subset)]
    if args.n_eval_queries is not None:
        extra_args += ["--n-eval-queries", str(args.n_eval_queries)]
    extra_args += ["--llm-backend", args.llm_backend]
    if args.llm_backend == "vllm":
        extra_args += ["--vllm-url", args.vllm_url]

    SWEEP_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    total_start = time.perf_counter()
    results = {}
    for gid in group_ids:
        ok = run_group(gid, extra_args)
        results[gid] = ok

    total_elapsed = time.perf_counter() - total_start

    print(f"\n{'='*70}")
    print("  SWEEP COMPLETE")
    print(f"{'='*70}")
    for gid in group_ids:
        status = "OK" if results[gid] else "FAILED"
        print(f"  Group {gid:>2}: {GROUP_NAMES.get(gid, '?'):<28} [{status}]")
    print(f"\n  Total time: {total_elapsed:.0f}s ({total_elapsed/3600:.1f}h)")
    print(f"  Results: {GLOBAL_CSV}")

    print_best_per_group()


if __name__ == "__main__":
    main()
