#!/usr/bin/env python3
"""Deduplicate ablation sweep CSVs (group1-group10).

Policy
------
- Within each group CSV, group rows by their full hyperparameter signature
  (every parameter column that exists in that file -- *not* just config_id,
  which is reused across runs and is not a unique key).
- For each signature, keep the single row with the best primary metric.
  Ties are broken by secondary metrics, then by the most recent timestamp.
- Drop any header-leak rows (where group_id == "group_id") and any merge
  conflict marker rows that crept into the CSVs.

Outputs
-------
- Rewrites each ``groupN_*.csv`` in place (deduplicated).
- Snapshots the originals to ``sweep_results/pre_dedup_backup/``.
- Regenerates ``sweep_results/global_sweep_results.csv`` as the union of the
  cleaned per-group files (using the union of all observed columns).
- Prints a per-group ``rows_before -> rows_after`` report and lists the
  signatures that were collapsed (with the chosen winner's metric).
"""

from __future__ import annotations

import csv
import shutil
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

SWEEP_DIR = Path(__file__).resolve().parent / "sweep_results"
BACKUP_DIR = SWEEP_DIR / "pre_dedup_backup"

GROUP_FILES = {
    1: "group1_chunk_geometry.csv",
    2: "group2_info_volume.csv",
    3: "group3_enhancement_stack.csv",
    4: "group4_heading_bias.csv",
    5: "group5_scope_filtering.csv",
    6: "group6_query_expansion.csv",
    7: "group7_vector_space.csv",
    8: "group8_llm_generation.csv",
    9: "group9_extractive_answer.csv",
    10: "group10_e2e_faithfulness.csv",
}

RETRIEVAL_GROUPS = {1, 3, 4, 5, 6, 7}
GENERATION_GROUPS = {2, 8, 10}
EXTRACTIVE_GROUPS = {9}

PARAM_COLS = [
    "chunk_size", "overlap", "embedding_model", "normalize", "index_type",
    "k", "use_expansion", "expansion_variant",
    "use_heading_bias", "heading_multiplier", "bias_profile",
    "marking_mag", "alloc_mag", "tech_mag",
    "use_scope_filter", "scope_min_count", "wide_fetch_multiplier",
    "context_sources", "per_source_text_cap",
    "llm_model", "llm_backend", "prompt_variant", "max_retries",
    "max_sentences", "max_chunks", "min_sentence_length", "diversity_threshold",
]

PRIMARY_BY_GROUP = {gid: "MRR" for gid in RETRIEVAL_GROUPS}
PRIMARY_BY_GROUP.update({gid: "faithfulness" for gid in GENERATION_GROUPS})
PRIMARY_BY_GROUP.update({gid: "faithfulness" for gid in EXTRACTIVE_GROUPS})

TIEBREAK_BY_GROUP = {gid: ("MAP", "NDCG_5", "Hit_5") for gid in RETRIEVAL_GROUPS}
TIEBREAK_BY_GROUP.update({
    2:  ("well_formedness", "citation_recall"),
    8:  ("well_formedness", "citation_recall"),
    10: ("well_formedness", "citation_recall"),
    9:  ("citation_precision", "citation_recall"),
})

CONFLICT_TOKENS = ("<<<<<<<", "=======", ">>>>>>>")


def _to_float(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return float("-inf")


def _parse_ts(v: str):
    if not v:
        return datetime.min
    try:
        return datetime.fromisoformat(v.replace("Z", "+00:00"))
    except ValueError:
        return datetime.min


def _read_csv(path: Path):
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        fields = list(reader.fieldnames or [])
        rows = []
        for r in reader:
            if r.get("group_id") == "group_id":
                continue
            if r.get("group_id") and any(tok in (r.get("group_id") or "") for tok in CONFLICT_TOKENS):
                continue
            rows.append(r)
    return rows, fields


def _signature(row: dict, cols: list[str]) -> tuple:
    return tuple(row.get(c, "") for c in cols)


def _ranking_key(row: dict, primary: str, tiebreaks: tuple[str, ...]):
    """Higher is better; ties broken by tiebreaks then by latest timestamp."""
    return (
        _to_float(row.get(primary)),
        *[_to_float(row.get(tb)) for tb in tiebreaks],
        _parse_ts(row.get("timestamp", "")),
    )


def dedup_group(gid: int, fname: str, report: list[str]):
    path = SWEEP_DIR / fname
    if not path.exists():
        report.append(f"  group {gid}: SKIPPED (file not found: {fname})")
        return None, None

    rows, fields = _read_csv(path)
    n_before = len(rows)
    if n_before == 0:
        report.append(f"  group {gid}: empty file")
        return [], fields

    sig_cols = [c for c in PARAM_COLS if c in fields]
    primary = PRIMARY_BY_GROUP[gid]
    tiebreaks = TIEBREAK_BY_GROUP.get(gid, ())

    by_sig: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        by_sig[_signature(r, sig_cols)].append(r)

    kept: list[dict] = []
    collapsed = 0
    collapse_examples = []
    for sig, lst in by_sig.items():
        if len(lst) > 1:
            collapsed += 1
            best = max(lst, key=lambda r: _ranking_key(r, primary, tiebreaks))
            losers = [r for r in lst if r is not best]
            if len(collapse_examples) < 5:
                vals = [_to_float(r.get(primary)) for r in lst]
                collapse_examples.append(
                    f"      sig#{collapsed:>3d}: {len(lst)} rows, "
                    f"{primary} range [{min(vals):.4f}, {max(vals):.4f}], "
                    f"kept {primary}={_to_float(best.get(primary)):.4f}"
                )
            kept.append(best)
            del losers
        else:
            kept.append(lst[0])

    kept.sort(key=lambda r: _to_float(r.get("config_id")))

    n_after = len(kept)
    dropped = n_before - n_after
    report.append(
        f"  group {gid:>2d} ({fname}): {n_before:>4d} -> {n_after:>4d} rows "
        f"({dropped:>3d} dropped, {collapsed} signatures collapsed, "
        f"primary={primary})"
    )
    if collapse_examples:
        report.extend(collapse_examples)

    return kept, fields


def write_csv(path: Path, fields: list[str], rows: list[dict]):
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def regenerate_global(per_group: dict[int, tuple[list[dict], list[str]]]):
    union_fields: list[str] = []
    seen = set()
    for _, (rows, fields) in sorted(per_group.items()):
        for f in fields:
            if f not in seen:
                seen.add(f)
                union_fields.append(f)

    all_rows: list[dict] = []
    for gid, (rows, _) in sorted(per_group.items()):
        for r in rows:
            all_rows.append({k: r.get(k, "") for k in union_fields})

    out = SWEEP_DIR / "global_sweep_results.csv"
    write_csv(out, union_fields, all_rows)
    return out, len(all_rows)


def main():
    if not SWEEP_DIR.exists():
        print(f"ERROR: sweep dir not found: {SWEEP_DIR}", file=sys.stderr)
        sys.exit(1)

    BACKUP_DIR.mkdir(exist_ok=True)
    print(f"[backup] snapshotting originals to {BACKUP_DIR}")
    for fname in list(GROUP_FILES.values()) + ["global_sweep_results.csv"]:
        src = SWEEP_DIR / fname
        if src.exists():
            shutil.copy2(src, BACKUP_DIR / fname)

    report: list[str] = []
    per_group: dict[int, tuple[list[dict], list[str]]] = {}
    print()
    print("=" * 78)
    print("Per-group deduplication")
    print("=" * 78)
    for gid in sorted(GROUP_FILES.keys()):
        rows, fields = dedup_group(gid, GROUP_FILES[gid], report)
        if rows is None:
            continue
        per_group[gid] = (rows, fields)
        write_csv(SWEEP_DIR / GROUP_FILES[gid], fields, rows)

    for line in report:
        print(line)

    print()
    print("=" * 78)
    print("Regenerating global_sweep_results.csv")
    print("=" * 78)
    out, n = regenerate_global(per_group)
    print(f"  wrote {out.name} with {n} rows ({len(per_group)} groups)")

    print()
    print("Done. Originals are preserved in:", BACKUP_DIR)


if __name__ == "__main__":
    main()
