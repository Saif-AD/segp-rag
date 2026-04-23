#!/usr/bin/env python3
"""
Multi-GPU parallel dispatcher for ablation sweep scripts.

Detects available GPUs (CUDA, MPS, or CPU-only), shards each group's
permutations across workers, and launches them as subprocesses with
per-GPU environment isolation.

Strategies:
  - CUDA multi-GPU: each worker gets CUDA_VISIBLE_DEVICES pinned to one GPU
  - MPS (Apple Silicon): workers share the single GPU, parallelism via processes
  - CPU-only: pure process parallelism

Granularity vs runs:
  - Full run (final results): no --subset, no --n-eval-queries (use full eval set).
  - Quick run: --subset N (fewer configs) and/or --n-eval-queries M (fewer queries per config).
  - For stability: re-run key groups (e.g. 2,8,10) and compare metrics.
  See eval/SWEEP_SUMMARY.md for details.

Usage:
    python eval/sweep_dispatch.py --groups 1,3,5
    python eval/sweep_dispatch.py --groups all --gpus 0,1,2,3
    python eval/sweep_dispatch.py --groups all --n-eval-queries 30   # quick
    python eval/sweep_dispatch.py --groups 2,8 --subset 10 --n-eval-queries 20
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_EVAL_DIR = Path(__file__).resolve().parent
_SWEEPS_DIR = _EVAL_DIR / "sweeps"
_PROJECT_ROOT = _EVAL_DIR.parent
SWEEP_RESULTS_DIR = _EVAL_DIR / "sweep_results"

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

RETRIEVAL_ONLY_GROUPS = {1, 3, 4, 5, 6, 7, 9}
GENERATION_GROUPS = {2, 8, 10}


# ---------------------------------------------------------------------------
# GPU detection
# ---------------------------------------------------------------------------

@dataclass
class ComputeInfo:
    backend: str              # "cuda", "mps", "cpu"
    device_ids: List[int]     # e.g. [0, 1, 2, 3] for CUDA
    device_count: int


def detect_compute() -> ComputeInfo:
    """Detect available GPU/accelerator resources."""
    try:
        import torch
        if torch.cuda.is_available():
            n = torch.cuda.device_count()
            names = [torch.cuda.get_device_name(i) for i in range(n)]
            print(f"[dispatch] CUDA detected: {n} GPU(s)")
            for i, name in enumerate(names):
                print(f"  GPU {i}: {name}")
            return ComputeInfo("cuda", list(range(n)), n)
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            print("[dispatch] MPS (Apple Silicon) detected: 1 device")
            return ComputeInfo("mps", [0], 1)
    except ImportError:
        pass
    print("[dispatch] No GPU detected, using CPU")
    return ComputeInfo("cpu", [], 0)


def parse_gpu_arg(gpu_str: str, compute: ComputeInfo) -> List[int]:
    """Parse --gpus argument into a list of device IDs."""
    if gpu_str == "auto":
        return compute.device_ids if compute.device_ids else [0]
    if gpu_str == "cpu":
        return []
    try:
        ids = [int(x.strip()) for x in gpu_str.split(",")]
        return ids
    except ValueError:
        print(f"[dispatch] Warning: could not parse --gpus '{gpu_str}', using auto")
        return compute.device_ids if compute.device_ids else [0]


# ---------------------------------------------------------------------------
# Worker launch
# ---------------------------------------------------------------------------

@dataclass
class WorkerResult:
    group_id: int
    shard_id: int
    returncode: int
    elapsed_s: float
    stdout: str
    stderr: str


def _launch_worker(
    script_path: Path,
    shard_id: int,
    num_shards: int,
    gpu_id: Optional[int],
    backend: str,
    extra_args: List[str],
) -> WorkerResult:
    """Launch a single sweep shard as a subprocess."""
    env = os.environ.copy()

    if backend == "cuda" and gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    elif backend == "mps":
        pass  # MPS uses a single device, no env var needed
    elif backend == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""

    cmd = [
        sys.executable, str(script_path),
        "--shard-id", str(shard_id),
        "--num-shards", str(num_shards),
    ] + extra_args

    group_id = int(script_path.stem.split("group")[1].split("_")[0])
    t0 = time.perf_counter()

    try:
        proc = subprocess.run(
            cmd, env=env, capture_output=True, text=True, timeout=86400,
        )
        elapsed = time.perf_counter() - t0
        return WorkerResult(
            group_id=group_id, shard_id=shard_id,
            returncode=proc.returncode, elapsed_s=elapsed,
            stdout=proc.stdout[-2000:] if proc.stdout else "",
            stderr=proc.stderr[-2000:] if proc.stderr else "",
        )
    except subprocess.TimeoutExpired:
        elapsed = time.perf_counter() - t0
        return WorkerResult(
            group_id=group_id, shard_id=shard_id,
            returncode=-1, elapsed_s=elapsed,
            stdout="", stderr="TIMEOUT after 24h",
        )


# ---------------------------------------------------------------------------
# Dispatching
# ---------------------------------------------------------------------------

def dispatch_group(
    group_id: int,
    gpu_ids: List[int],
    backend: str,
    workers_per_gpu: int,
    extra_args: List[str],
) -> List[WorkerResult]:
    """Dispatch all shards of one group across GPUs."""
    script = _SWEEPS_DIR / GROUP_SCRIPTS[group_id]
    if not script.exists():
        print(f"  [group {group_id}] Script not found: {script}")
        return []

    if gpu_ids:
        num_workers = len(gpu_ids) * workers_per_gpu
    else:
        num_workers = max(workers_per_gpu, 1)

    print(f"\n{'='*70}")
    print(f"  Dispatching Group {group_id}: {GROUP_NAMES[group_id]}")
    print(f"  Script: {script.name}")
    print(f"  Workers: {num_workers} (GPUs: {gpu_ids or ['CPU']}, "
          f"{workers_per_gpu}/device)")
    print(f"{'='*70}")

    results: List[WorkerResult] = []

    if num_workers == 1:
        r = _launch_worker(script, 0, 1, gpu_ids[0] if gpu_ids else None,
                           backend, extra_args)
        results.append(r)
    else:
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = {}
            for shard_id in range(num_workers):
                gpu_id = gpu_ids[shard_id % len(gpu_ids)] if gpu_ids else None
                future = executor.submit(
                    _launch_worker, script, shard_id, num_workers,
                    gpu_id, backend, extra_args,
                )
                futures[future] = shard_id

            for future in as_completed(futures):
                shard_id = futures[future]
                try:
                    r = future.result()
                    status = "OK" if r.returncode == 0 else f"FAIL(rc={r.returncode})"
                    print(f"  Shard {shard_id}: {status} in {r.elapsed_s:.1f}s")
                    if r.returncode != 0 and r.stderr:
                        for line in r.stderr.strip().split("\n")[-5:]:
                            print(f"    stderr: {line}")
                    results.append(r)
                except Exception as exc:
                    print(f"  Shard {shard_id}: EXCEPTION {exc}")
                    results.append(WorkerResult(
                        group_id=group_id, shard_id=shard_id,
                        returncode=-2, elapsed_s=0, stdout="", stderr=str(exc),
                    ))

    return results


def merge_global_csv():
    """Merge per-group CSVs into the global results CSV (dedup by group+config_id)."""
    global_path = SWEEP_RESULTS_DIR / "global_sweep_results.csv"
    if global_path.exists():
        print(f"\nGlobal CSV already maintained incrementally: {global_path}")
        row_count = sum(1 for _ in open(global_path)) - 1
        print(f"  Total rows: {row_count}")
        return

    print("\nNo global CSV found (workers write incrementally during execution).")


def print_summary(all_results: Dict[int, List[WorkerResult]]):
    """Print a dispatch summary table."""
    print(f"\n{'='*70}")
    print("  DISPATCH SUMMARY")
    print(f"{'='*70}")
    print(f"  {'Group':<8} {'Name':<28} {'Workers':<10} {'Status':<10} {'Time':<10}")
    print(f"  {'-'*66}")

    for gid in sorted(all_results.keys()):
        results = all_results[gid]
        name = GROUP_NAMES.get(gid, "?")
        n_workers = len(results)
        failures = sum(1 for r in results if r.returncode != 0)
        total_time = max((r.elapsed_s for r in results), default=0)
        status = "OK" if failures == 0 else f"{failures} FAIL"
        print(f"  {gid:<8} {name:<28} {n_workers:<10} {status:<10} {total_time:.0f}s")

    total_wall = sum(
        max((r.elapsed_s for r in results), default=0)
        for results in all_results.values()
    )
    print(f"\n  Total wall-clock (sequential groups): {total_wall:.0f}s "
          f"({total_wall/3600:.1f}h)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Multi-GPU parallel dispatcher for ablation sweeps",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --groups 1,3,5                    # retrieval-only groups
  %(prog)s --groups all --gpus 0,1,2,3       # all groups on 4 GPUs (full run)
  %(prog)s --groups all --n-eval-queries 30  # quick: 30 queries per config
  %(prog)s --groups 2,8 --subset 10 --n-eval-queries 20  # quick generation check
  %(prog)s --dry-run --groups all             # show plan without running
""",
    )
    parser.add_argument(
        "--groups", type=str, default="all",
        help="Comma-separated group IDs to run, or 'all' (default: all)",
    )
    parser.add_argument(
        "--gpus", type=str, default="auto",
        help="GPU IDs: 'auto', 'cpu', or comma-separated IDs (default: auto)",
    )
    parser.add_argument(
        "-w", "--workers-per-gpu", type=int, default=1,
        help="Number of parallel workers per GPU (default: 1)",
    )
    parser.add_argument(
        "--max-workers", type=int, default=None,
        help="Override total max workers (ignores --workers-per-gpu)",
    )
    parser.add_argument(
        "--parallel-groups", action="store_true",
        help="Run groups in parallel instead of sequentially",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print dispatch plan without executing",
    )
    parser.add_argument(
        "--subset", type=int, default=None,
        help="Pass --subset N to each sweep script",
    )
    parser.add_argument(
        "--retrieval-only", action="store_true",
        help="Only run retrieval-only groups (skip generation groups 2, 8, 10)",
    )
    parser.add_argument(
        "--llm-backend", choices=["ollama", "vllm"], default="ollama",
        help="LLM inference backend passed to generation sweeps (default: ollama)",
    )
    parser.add_argument(
        "--vllm-url", type=str, default="http://localhost:8000/v1",
        help="vLLM OpenAI-compatible API base URL (default: http://localhost:8000/v1)",
    )
    parser.add_argument(
        "--n-eval-queries", type=int, default=None,
        help="Use first N eval items per config (default: all). Quick runs.",
    )
    args = parser.parse_args()

    # Parse groups
    if args.groups == "all":
        group_ids = sorted(GROUP_SCRIPTS.keys())
    else:
        group_ids = [int(x.strip()) for x in args.groups.split(",")]

    if args.retrieval_only:
        group_ids = [g for g in group_ids if g in RETRIEVAL_ONLY_GROUPS]

    # Detect compute
    compute = detect_compute()
    gpu_ids = parse_gpu_arg(args.gpus, compute)

    if args.max_workers:
        workers_per_gpu = max(1, args.max_workers // max(len(gpu_ids), 1))
    else:
        workers_per_gpu = args.workers_per_gpu

    # Build extra args for sweep scripts
    extra_args: List[str] = []
    if args.subset is not None:
        extra_args += ["--subset", str(args.subset)]
    if args.n_eval_queries is not None:
        extra_args += ["--n-eval-queries", str(args.n_eval_queries)]
    extra_args += ["--llm-backend", args.llm_backend]
    if args.llm_backend == "vllm":
        extra_args += ["--vllm-url", args.vllm_url]

    # Dry run
    if args.dry_run:
        print("\n[DRY RUN] Dispatch Plan:")
        print(f"  Compute backend: {compute.backend}")
        print(f"  LLM backend: {args.llm_backend}"
              + (f" ({args.vllm_url})" if args.llm_backend == "vllm" else ""))
        print(f"  GPUs: {gpu_ids or ['CPU']}")
        print(f"  Workers/GPU: {workers_per_gpu}")
        total_workers = len(gpu_ids) * workers_per_gpu if gpu_ids else workers_per_gpu
        print(f"  Total workers per group: {total_workers}")
        if args.n_eval_queries is not None:
            print(f"  N eval queries: {args.n_eval_queries} (quick run)")
        print(f"  Extra args: {extra_args}")
        print()
        for gid in group_ids:
            gtype = "GENERATION" if gid in GENERATION_GROUPS else "RETRIEVAL"
            print(f"  Group {gid:>2}: {GROUP_NAMES[gid]:<28} [{gtype}] "
                  f"-> {GROUP_SCRIPTS[gid]}")

        # Run --dry-run on each script to get permutation counts (cold imports can exceed 30s on clusters)
        print("\nPermutation counts:")
        dry_run_timeout_s = int(os.environ.get("SWEEP_DRY_RUN_SCRIPT_TIMEOUT", "600"))
        for gid in group_ids:
            script = _SWEEPS_DIR / GROUP_SCRIPTS[gid]
            if script.exists():
                try:
                    p = subprocess.run(
                        [sys.executable, str(script), "--dry-run"],
                        capture_output=True, text=True, timeout=dry_run_timeout_s,
                    )
                    count_line = p.stdout.strip()
                    if p.returncode != 0 and p.stderr:
                        count_line = f"(exit {p.returncode}) {count_line or p.stderr[:200]}"
                    print(f"  Group {gid:>2}: {count_line}")
                except subprocess.TimeoutExpired:
                    print(f"  Group {gid:>2}: (timeout after {dry_run_timeout_s}s — "
                          f"set SWEEP_DRY_RUN_SCRIPT_TIMEOUT to increase)")
        return

    # Execute
    SWEEP_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_results: Dict[int, List[WorkerResult]] = {}
    dispatch_start = time.perf_counter()

    print(f"\n[dispatch] Starting sweep of {len(group_ids)} groups")
    print(f"  Backend: {compute.backend}, GPUs: {gpu_ids or ['CPU']}, "
          f"Workers/GPU: {workers_per_gpu}")

    if args.parallel_groups:
        # Launch all groups in parallel (each group gets its own set of workers)
        all_futures = {}
        with ProcessPoolExecutor(max_workers=len(group_ids)) as group_executor:
            for gid in group_ids:
                future = group_executor.submit(
                    dispatch_group, gid, gpu_ids, compute.backend,
                    workers_per_gpu, extra_args,
                )
                all_futures[future] = gid

            for future in as_completed(all_futures):
                gid = all_futures[future]
                try:
                    all_results[gid] = future.result()
                except Exception as exc:
                    print(f"  Group {gid} dispatch failed: {exc}")
                    all_results[gid] = []
    else:
        # Sequential group execution (default, more predictable)
        for gid in group_ids:
            results = dispatch_group(
                gid, gpu_ids, compute.backend, workers_per_gpu, extra_args,
            )
            all_results[gid] = results

    dispatch_elapsed = time.perf_counter() - dispatch_start
    print(f"\n[dispatch] All groups complete in {dispatch_elapsed:.0f}s "
          f"({dispatch_elapsed/3600:.1f}h)")

    merge_global_csv()
    print_summary(all_results)


if __name__ == "__main__":
    main()
