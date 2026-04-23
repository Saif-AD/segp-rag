#!/usr/bin/env python3
"""Analyse ablation sweep CSVs (group1–group10) and report key metrics."""

import csv
import os
import sys
from collections import Counter
from pathlib import Path

SWEEP_DIR = Path(__file__).resolve().parent / "sweep_results"

GROUP_FILES = {
    1:  "group1_chunk_geometry.csv",
    2:  "group2_info_volume.csv",
    3:  "group3_enhancement_stack.csv",
    4:  "group4_heading_bias.csv",
    5:  "group5_scope_filtering.csv",
    6:  "group6_query_expansion.csv",
    7:  "group7_vector_space.csv",
    8:  "group8_llm_generation.csv",
    9:  "group9_extractive_answer.csv",
    10: "group10_e2e_faithfulness.csv",
}

RETRIEVAL_GROUPS = {1, 3, 4, 5, 6, 7}
GENERATION_GROUPS = {2, 8, 10}
EXTRACTIVE_GROUPS = {9}

INTERESTING_PARAMS = [
    "chunk_size", "overlap", "embedding_model", "normalize", "index_type",
    "k", "use_expansion", "expansion_variant", "use_heading_bias",
    "heading_multiplier", "bias_profile", "marking_mag", "alloc_mag",
    "tech_mag", "use_scope_filter", "scope_min_count", "wide_fetch_multiplier",
    "context_sources", "per_source_text_cap", "llm_model", "prompt_variant",
    "max_retries", "max_sentences", "max_chunks", "min_sentence_length",
    "diversity_threshold",
]


def load_csv(path: Path) -> list[dict]:
    """Load CSV, dropping any duplicate header rows embedded in the data."""
    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        header_fields = reader.fieldnames
        for row in reader:
            if row.get("group_id") == "group_id":
                continue
            rows.append(row)
    return rows, header_fields


def safe_float(val, default=None):
    try:
        return float(val)
    except (ValueError, TypeError):
        return default


def primary_metric(group_id: int) -> str:
    if group_id in RETRIEVAL_GROUPS:
        return "MRR"
    elif group_id in GENERATION_GROUPS:
        return "faithfulness"
    elif group_id in EXTRACTIVE_GROUPS:
        return "faithfulness"
    return "MRR"


def get_varied_params(rows: list[dict]) -> list[str]:
    """Return param columns whose values actually vary across rows."""
    varied = []
    for p in INTERESTING_PARAMS:
        vals = {r.get(p) for r in rows}
        if len(vals) > 1:
            varied.append(p)
    return varied


def print_separator(char="=", width=90):
    print(char * width)


def analyse_group(group_id: int, filename: str):
    path = SWEEP_DIR / filename
    if not path.exists():
        print(f"  FILE NOT FOUND: {path}")
        return

    rows, header_fields = load_csv(path)
    metric_col = primary_metric(group_id)
    metric_type = "MRR" if group_id in RETRIEVAL_GROUPS else "faithfulness"

    print_separator()
    print(f"GROUP {group_id}: {filename}")
    print_separator("-")
    print(f"  Data rows (excl. dup headers): {len(rows)}")

    vals = [safe_float(r.get(metric_col)) for r in rows]
    vals = [v for v in vals if v is not None]

    if not vals:
        print(f"  WARNING: no valid {metric_col} values found!")
        return

    best_val = max(vals)
    worst_val = min(vals)
    mean_val = sum(vals) / len(vals)

    print(f"  Primary metric: {metric_col}")
    print(f"    min  = {worst_val:.6f}")
    print(f"    max  = {best_val:.6f}")
    print(f"    mean = {mean_val:.6f}")
    print(f"    count= {len(vals)}")

    best_row = max(rows, key=lambda r: safe_float(r.get(metric_col), -1))
    varied = get_varied_params(rows)

    print(f"\n  Best config (by {metric_col} = {safe_float(best_row.get(metric_col)):.6f}):")
    print(f"    config_id = {best_row.get('config_id')}")
    if varied:
        print(f"    Varied parameters:")
        for p in varied:
            print(f"      {p:30s} = {best_row.get(p)}")
    else:
        print(f"    (no parameters vary — single-config sweep or identical configs)")

    extra_metrics = []
    for m in ["MRR", "MAP", "NDCG_5", "Hit_1", "Hit_3", "Hit_5", "P_5", "R_5",
              "scope_contamination", "scope_precision",
              "well_formedness", "refusal_accuracy", "faithfulness",
              "citation_precision", "citation_recall", "citation_density", "uncited_rate"]:
        if m in (header_fields or []) and m != metric_col:
            v = safe_float(best_row.get(m))
            if v is not None:
                extra_metrics.append((m, v))
    if extra_metrics:
        print(f"    Other metrics for best config:")
        for m, v in extra_metrics:
            print(f"      {m:30s} = {v:.6f}")

    return rows, header_fields


def analyse_generation_group(group_id: int, rows: list[dict], header_fields: list[str]):
    """Extra analysis for generation groups (2, 8, 10): check refusal bug."""
    print(f"\n  --- Generation-specific checks (Group {group_id}) ---")

    faith_vals = [safe_float(r.get("faithfulness"), 0) for r in rows]
    wf_vals = [safe_float(r.get("well_formedness"), 0) for r in rows]

    nonzero_faith = [v for v in faith_vals if v > 0]
    nonzero_wf = [v for v in wf_vals if v > 0]

    print(f"    Total rows: {len(rows)}")
    print(f"    Rows with faithfulness > 0:    {len(nonzero_faith)} / {len(faith_vals)}")
    print(f"    Rows with well_formedness > 0:  {len(nonzero_wf)} / {len(wf_vals)}")

    if nonzero_faith:
        avg_f = sum(nonzero_faith) / len(nonzero_faith)
        print(f"    Avg faithfulness (non-zero):   {avg_f:.6f}")
    else:
        print(f"    Avg faithfulness (non-zero):   N/A — ALL faithfulness values are 0!")
        print(f"    >>> LIKELY REFUSAL BUG: LLM refused to answer, producing 0 faithfulness")

    if nonzero_wf:
        avg_wf = sum(nonzero_wf) / len(nonzero_wf)
        print(f"    Avg well_formedness (non-zero):{avg_wf:.6f}")
    elif "well_formedness" in (header_fields or []):
        print(f"    Avg well_formedness (non-zero):N/A — ALL well_formedness values are 0!")


def analyse_extractive(group_id: int, rows: list[dict]):
    """Report faithfulness range for group 9."""
    print(f"\n  --- Extractive answer checks (Group {group_id}) ---")
    faith_vals = [safe_float(r.get("faithfulness")) for r in rows]
    faith_vals = [v for v in faith_vals if v is not None]
    if faith_vals:
        print(f"    Faithfulness range: [{min(faith_vals):.6f}, {max(faith_vals):.6f}]")
        print(f"    Mean: {sum(faith_vals)/len(faith_vals):.6f}")
        nonzero = [v for v in faith_vals if v > 0]
        print(f"    Non-zero: {len(nonzero)} / {len(faith_vals)}")
    else:
        print(f"    No faithfulness values found.")


def check_anomalies(group_id: int, rows: list[dict], header_fields: list[str]):
    """Report anomalies: all-zero rows, duplicate config_ids, identical metrics."""
    print(f"\n  --- Anomaly checks (Group {group_id}) ---")

    metric_cols = [c for c in (header_fields or []) if c in {
        "MRR", "MAP", "NDCG_5", "Hit_1", "Hit_3", "Hit_5", "P_5", "R_5",
        "scope_contamination", "scope_precision",
        "well_formedness", "refusal_accuracy", "faithfulness",
        "citation_precision", "citation_recall", "citation_density", "uncited_rate",
    }]

    all_zero_count = 0
    for i, r in enumerate(rows):
        vals = [safe_float(r.get(c), 0) for c in metric_cols]
        if all(v == 0 for v in vals):
            all_zero_count += 1
    if all_zero_count:
        print(f"    ALL-ZERO metric rows: {all_zero_count} / {len(rows)}")
    else:
        print(f"    No all-zero metric rows.")

    config_ids = [r.get("config_id") for r in rows]
    cid_counts = Counter(config_ids)
    dups = {k: v for k, v in cid_counts.items() if v > 1}
    if dups:
        print(f"    Duplicate config_ids: {len(dups)} IDs appear >1 time")
        for cid, cnt in sorted(dups.items(), key=lambda x: -x[1])[:5]:
            print(f"      config_id={cid}: {cnt} rows")
        if len(dups) > 5:
            print(f"      ... and {len(dups)-5} more")
    else:
        print(f"    No duplicate config_ids.")

    metric_sigs = Counter()
    for r in rows:
        sig = tuple(r.get(c) for c in metric_cols)
        metric_sigs[sig] += 1
    identical = {k: v for k, v in metric_sigs.items() if v > 1}
    if identical:
        total_dup_rows = sum(v for v in identical.values())
        print(f"    Identical metric signatures: {len(identical)} unique sigs shared by {total_dup_rows} rows")
        for sig, cnt in sorted(identical.items(), key=lambda x: -x[1])[:3]:
            abbrev = {metric_cols[i]: sig[i] for i in range(min(4, len(sig)))}
            print(f"      {cnt} rows share: {abbrev}...")
    else:
        print(f"    No identical metric signatures across configs.")


def main():
    print()
    print_separator("*")
    print("  ABLATION SWEEP DATA ANALYSIS")
    print(f"  Data dir: {SWEEP_DIR}")
    print_separator("*")

    for gid in sorted(GROUP_FILES.keys()):
        result = analyse_group(gid, GROUP_FILES[gid])
        if result is None:
            continue
        rows, hdr = result

        if gid in GENERATION_GROUPS:
            analyse_generation_group(gid, rows, hdr)

        if gid in EXTRACTIVE_GROUPS:
            analyse_extractive(gid, rows)

        check_anomalies(gid, rows, hdr)
        print()

    print_separator("*")
    print("  SUMMARY")
    print_separator("*")

    print("\n  Best configs per group:\n")
    print(f"  {'Group':>6s}  {'Name':25s}  {'Metric':15s}  {'Best':>10s}  {'Rows':>6s}")
    print(f"  {'─'*6}  {'─'*25}  {'─'*15}  {'─'*10}  {'─'*6}")

    for gid in sorted(GROUP_FILES.keys()):
        path = SWEEP_DIR / GROUP_FILES[gid]
        if not path.exists():
            continue
        rows, _ = load_csv(path)
        mc = primary_metric(gid)
        vals = [safe_float(r.get(mc)) for r in rows]
        vals = [v for v in vals if v is not None]
        best = max(vals) if vals else 0
        name = GROUP_FILES[gid].replace(".csv", "").replace(f"group{gid}_", "")
        print(f"  {gid:>6d}  {name:25s}  {mc:15s}  {best:>10.6f}  {len(rows):>6d}")

    print()
    print_separator("*")
    print("  REFUSAL BUG VERDICT")
    print_separator("*")
    for gid in GENERATION_GROUPS:
        path = SWEEP_DIR / GROUP_FILES[gid]
        if not path.exists():
            continue
        rows, _ = load_csv(path)
        faith_vals = [safe_float(r.get("faithfulness"), 0) for r in rows]
        nonzero = sum(1 for v in faith_vals if v > 0)
        status = "OK" if nonzero > 0 else "AFFECTED (all faithfulness=0)"
        print(f"  Group {gid:>2d}: {nonzero:>4d}/{len(rows):>4d} non-zero faithfulness -> {status}")

    print()


if __name__ == "__main__":
    main()
