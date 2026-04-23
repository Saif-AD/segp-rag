#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import math
import re
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent.parent
SWEEPS_DIR = EVAL_DIR / "sweeps"
DEFAULT_OUT = EVAL_DIR / "sweep_results" / "arc_manifest.tsv"

GROUP_SCRIPTS = {
    1: "sweep_group1_chunk_geometry.py",
    2: "sweep_group2_info_volume.py",
    3: "sweep_group3_enhancement_stack.py",
    4: "sweep_group4_heading_bias.py",
    5: "sweep_group5_scope_filtering.py",
    6: "sweep_group6_query_expansion.py",
    7: "sweep_group7_vector_space.py",
    8: "sweep_group8_llm_generation.py",
    9: "sweep_group9_extractive_answer.py",
    10: "sweep_group10_e2e_faithfulness.py",
}


def parse_groups(arg: str) -> list[int]:
    if arg == "all":
        return sorted(GROUP_SCRIPTS.keys())
    return sorted(int(x.strip()) for x in arg.split(",") if x.strip())


def count_permutations(script_path: Path) -> int:
    script_text = script_path.read_text(encoding="utf-8")
    module = ast.parse(script_text)
    for node in module.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == "PARAM_GRID":
                try:
                    grid = ast.literal_eval(node.value)
                    total = 1
                    for values in grid.values():
                        total *= len(values)
                    return int(total)
                except Exception:
                    pass
    # Fallback to script docstring pattern "(123 permutations)".
    m = re.search(r"\((\d+)\s+permutations\)", script_text, flags=re.IGNORECASE)
    if m:
        return int(m.group(1))
    raise RuntimeError(f"Could not determine permutation count in {script_path}")


def choose_shards(perms: int, fixed: int | None, max_per_shard: int, max_shards: int) -> int:
    if fixed is not None:
        return max(1, fixed)
    shards = max(1, math.ceil(perms / max_per_shard))
    return min(shards, max_shards)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Slurm array manifest for sweep shards")
    ap.add_argument("--groups", type=str, default="all")
    ap.add_argument("--output", type=str, default=str(DEFAULT_OUT))
    ap.add_argument("--fixed-shards", type=int, default=None)
    ap.add_argument("--max-per-shard", type=int, default=24)
    ap.add_argument("--max-shards-per-group", type=int, default=16)
    args = ap.parse_args()

    out = Path(args.output).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    groups = parse_groups(args.groups)

    rows: list[str] = []
    total_tasks = 0

    print("Building ARC manifest...")
    for gid in groups:
        script = (SWEEPS_DIR / GROUP_SCRIPTS[gid]).resolve()
        perms = count_permutations(script)
        shards = choose_shards(perms, args.fixed_shards, args.max_per_shard, args.max_shards_per_group)
        total_tasks += shards
        print(f"  Group {gid:>2}: {perms:>4} permutations -> {shards:>2} shard(s)")
        for shard_id in range(shards):
            rows.append(f"{gid}\t{script}\t{shard_id}\t{shards}\t{perms}")

    with out.open("w", encoding="utf-8") as f:
        f.write("group_id\tscript_path\tshard_id\tnum_shards\tpermutations\n")
        for row in rows:
            f.write(row + "\n")

    print(f"\nManifest written: {out}")
    print(f"Total array tasks: {total_tasks}")


if __name__ == "__main__":
    main()
