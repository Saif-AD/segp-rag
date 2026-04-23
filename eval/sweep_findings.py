#!/usr/bin/env python3
"""Generate evidence summary from deduplicated sweep CSVs.

Outputs
-------
- ``sweep_results/SWEEP_FINDINGS.md`` -- human-readable report
- ``sweep_results/sweep_findings.json`` -- machine-readable summary

Per group, the report includes:
- Best configuration (varied parameters only) and its primary + secondary
  metrics.
- Marginal-mean parameter-effect tables: for each varied parameter, the
  mean primary metric across each level, with the range across levels (so
  we can see which knobs matter).

Pre-computed cross-group aggregates (used by the Phase 2 figures):
- Group 8: per-llm_model means + bootstrap 95% CIs for the answer-quality
  panel.
- Groups 2 + 10: faithfulness vs context_sources / per_source_text_cap,
  split by llm_model.
- Group 8: faithfulness / well_formedness / citation metrics by
  prompt_variant.
- Groups 8 + 10: Pareto frontier of (latency, faithfulness).
- Group 10: faithfulness heatmap cells over the most-varied parameter pair.
"""

from __future__ import annotations

import csv
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Iterable

SWEEP_DIR = Path(__file__).resolve().parent / "sweep_results"

GROUP_FILES = {
    1:  ("chunk_geometry",        "group1_chunk_geometry.csv"),
    2:  ("info_volume",           "group2_info_volume.csv"),
    3:  ("enhancement_stack",     "group3_enhancement_stack.csv"),
    4:  ("heading_bias",          "group4_heading_bias.csv"),
    5:  ("scope_filtering",       "group5_scope_filtering.csv"),
    6:  ("query_expansion",       "group6_query_expansion.csv"),
    7:  ("vector_space",          "group7_vector_space.csv"),
    8:  ("llm_generation",        "group8_llm_generation.csv"),
    9:  ("extractive_answer",     "group9_extractive_answer.csv"),
    10: ("e2e_faithfulness",      "group10_e2e_faithfulness.csv"),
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

METRIC_COLS = [
    "MRR", "MAP", "NDCG_5", "Hit_1", "Hit_3", "Hit_5", "P_5", "R_5",
    "scope_contamination", "scope_precision",
    "faithfulness", "well_formedness", "refusal_accuracy",
    "citation_precision", "citation_recall", "citation_density", "uncited_rate",
    "time_per_query_retrieval_ms", "time_per_query_generation_ms",
    "time_total_s", "time_indexing_s",
]

PRIMARY = {gid: "MRR" for gid in RETRIEVAL_GROUPS}
PRIMARY.update({gid: "faithfulness" for gid in GENERATION_GROUPS | EXTRACTIVE_GROUPS})

BOOTSTRAP_N = 2000
RNG = random.Random(20260417)


def to_float(v):
    try:
        return float(v)
    except (ValueError, TypeError):
        return None


def read_group(gid: int) -> tuple[list[dict], list[str]]:
    path = SWEEP_DIR / GROUP_FILES[gid][1]
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        fields = list(reader.fieldnames or [])
        rows = [r for r in reader if r.get("group_id") != "group_id"]
    return rows, fields


def varied_params(rows: list[dict], fields: list[str]) -> list[str]:
    out = []
    for c in PARAM_COLS:
        if c not in fields:
            continue
        vals = {r.get(c) for r in rows}
        if len(vals) > 1:
            out.append(c)
    return out


def best_row(rows: list[dict], primary: str) -> dict:
    return max(rows, key=lambda r: (to_float(r.get(primary)) or float("-inf")))


def mean_sem(values: Iterable[float]) -> tuple[float, float, int]:
    vs = [v for v in values if v is not None]
    n = len(vs)
    if n == 0:
        return float("nan"), float("nan"), 0
    m = statistics.fmean(vs)
    if n < 2:
        return m, 0.0, n
    sd = statistics.stdev(vs)
    return m, sd / math.sqrt(n), n


def bootstrap_ci(values: list[float], iters: int = BOOTSTRAP_N) -> tuple[float, float]:
    vs = [v for v in values if v is not None]
    if len(vs) < 2:
        return (float("nan"), float("nan"))
    means = []
    n = len(vs)
    for _ in range(iters):
        sample = [vs[RNG.randrange(n)] for _ in range(n)]
        means.append(statistics.fmean(sample))
    means.sort()
    lo = means[int(0.025 * iters)]
    hi = means[int(0.975 * iters)]
    return (lo, hi)


def parameter_effects(rows: list[dict], primary: str, params: list[str]) -> list[dict]:
    effects = []
    for p in params:
        groups = defaultdict(list)
        for r in rows:
            v = to_float(r.get(primary))
            if v is None:
                continue
            groups[r.get(p)].append(v)
        if not groups:
            continue
        levels = []
        for level, vs in sorted(groups.items(), key=lambda kv: (-statistics.fmean(kv[1]), kv[0])):
            mean = statistics.fmean(vs)
            sem = statistics.stdev(vs) / math.sqrt(len(vs)) if len(vs) >= 2 else 0.0
            levels.append({
                "level": level,
                "mean": mean,
                "sem": sem,
                "n": len(vs),
                "min": min(vs),
                "max": max(vs),
            })
        means = [lv["mean"] for lv in levels]
        effects.append({
            "param": p,
            "levels": levels,
            "range": max(means) - min(means),
            "best_level": levels[0]["level"],
            "best_mean": levels[0]["mean"],
            "worst_level": levels[-1]["level"],
            "worst_mean": levels[-1]["mean"],
        })
    effects.sort(key=lambda e: -e["range"])
    return effects


def per_model_panel(rows: list[dict]) -> list[dict]:
    """Group 8 model comparison panel."""
    metrics = ["faithfulness", "citation_precision", "citation_recall",
               "citation_density", "well_formedness", "refusal_accuracy",
               "uncited_rate"]
    by_model: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_model[r.get("llm_model")].append(r)

    out = []
    for model, lst in sorted(by_model.items()):
        entry = {"llm_model": model, "n_configs": len(lst), "metrics": {}}
        for m in metrics:
            vals = [to_float(r.get(m)) for r in lst]
            mean, sem, n = mean_sem(vals)
            lo, hi = bootstrap_ci([v for v in vals if v is not None])
            entry["metrics"][m] = {"mean": mean, "sem": sem, "ci_lo": lo, "ci_hi": hi, "n": n}
        out.append(entry)
    return out


def context_capacity_table(rows_g2: list[dict], rows_g10: list[dict]) -> list[dict]:
    """Faithfulness vs context_sources & per_source_text_cap, split by model.

    Mixes Group 2 (varies cap) and Group 10 (cap fixed) rows; we tag the
    source group so the figure can decide whether to facet.
    """
    out = []
    for src, rows in [("group2", rows_g2), ("group10", rows_g10)]:
        cells: dict[tuple, list[float]] = defaultdict(list)
        for r in rows:
            f = to_float(r.get("faithfulness"))
            if f is None:
                continue
            key = (r.get("llm_model"), r.get("context_sources"), r.get("per_source_text_cap"), r.get("k"))
            cells[key].append(f)
        for key, vals in sorted(cells.items()):
            mean, sem, n = mean_sem(vals)
            out.append({
                "source": src,
                "llm_model": key[0],
                "context_sources": key[1],
                "per_source_text_cap": key[2],
                "k": key[3],
                "faithfulness_mean": mean,
                "faithfulness_sem": sem,
                "n": n,
            })
    return out


def prompt_variant_table(rows: list[dict]) -> list[dict]:
    """Group 8: faithfulness/well-formedness/citation by prompt_variant."""
    metrics = ["faithfulness", "well_formedness", "citation_precision",
               "citation_recall", "uncited_rate", "refusal_accuracy"]
    out = []
    by_variant: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_variant[r.get("prompt_variant")].append(r)
    for variant, lst in sorted(by_variant.items()):
        entry = {"prompt_variant": variant, "n_configs": len(lst), "metrics": {}}
        for m in metrics:
            vals = [to_float(r.get(m)) for r in lst]
            mean, sem, n = mean_sem(vals)
            lo, hi = bootstrap_ci([v for v in vals if v is not None])
            entry["metrics"][m] = {"mean": mean, "sem": sem, "ci_lo": lo, "ci_hi": hi, "n": n}
        # Also: per-model means within this prompt variant
        per_model = defaultdict(list)
        for r in lst:
            f = to_float(r.get("faithfulness"))
            if f is not None:
                per_model[r.get("llm_model")].append(f)
        entry["per_model_faithfulness"] = {
            mdl: {"mean": statistics.fmean(vs), "n": len(vs)}
            for mdl, vs in sorted(per_model.items())
        }
        out.append(entry)
    return out


def pareto_frontier(rows: list[dict], src_label: str) -> dict:
    """Pareto front of (time_per_query_generation_ms ASC, faithfulness DESC)."""
    pts = []
    for r in rows:
        t = to_float(r.get("time_per_query_generation_ms"))
        f = to_float(r.get("faithfulness"))
        if t is None or f is None or t <= 0:
            continue
        pts.append({
            "source": src_label,
            "config_id": r.get("config_id"),
            "llm_model": r.get("llm_model"),
            "prompt_variant": r.get("prompt_variant"),
            "context_sources": r.get("context_sources"),
            "k": r.get("k"),
            "time_per_query_generation_ms": t,
            "faithfulness": f,
            "well_formedness": to_float(r.get("well_formedness")),
            "citation_precision": to_float(r.get("citation_precision")),
        })
    pts.sort(key=lambda p: (p["time_per_query_generation_ms"], -p["faithfulness"]))
    frontier = []
    best_f = -math.inf
    for p in pts:
        if p["faithfulness"] > best_f:
            frontier.append(p)
            best_f = p["faithfulness"]
    return {"all_points": pts, "frontier": frontier}


def heatmap_cells(rows: list[dict], row_param: str, col_param: str, metric: str) -> dict:
    """Cell-wise mean of `metric` across (row_param, col_param)."""
    cells: dict[tuple, list[float]] = defaultdict(list)
    for r in rows:
        v = to_float(r.get(metric))
        if v is None:
            continue
        cells[(r.get(row_param), r.get(col_param))].append(v)
    rows_axis = sorted({k[0] for k in cells})
    cols_axis = sorted({k[1] for k in cells})
    matrix = []
    for rkey in rows_axis:
        line = []
        for ckey in cols_axis:
            vs = cells.get((rkey, ckey), [])
            line.append({
                "mean": statistics.fmean(vs) if vs else None,
                "n": len(vs),
            })
        matrix.append(line)
    return {
        "row_param": row_param,
        "col_param": col_param,
        "metric": metric,
        "row_levels": rows_axis,
        "col_levels": cols_axis,
        "cells": matrix,
    }


def fmt(v, fmt_spec=".4f"):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    if isinstance(v, float):
        return format(v, fmt_spec)
    return str(v)


def render_markdown(summary: dict) -> str:
    L = []
    L.append("# Sweep Findings\n")
    L.append("Generated by `eval/sweep_findings.py` from the deduplicated "
             "per-group CSVs in `eval/sweep_results/`.\n")
    L.append("Deduplication policy: keep the row with the best primary metric "
             "per unique hyperparameter signature. The original CSVs (with "
             "replicate runs intact) are preserved in "
             "`sweep_results/pre_dedup_backup/`.\n")

    L.append("\n## Per-group summary\n")
    L.append("| Group | Name | Primary | Best | Mean | Worst | n_configs |")
    L.append("|------:|------|---------|------:|------:|------:|----------:|")
    for gid in sorted(summary["per_group"]):
        g = summary["per_group"][gid]
        L.append(
            f"| {gid} | {g['name']} | {g['primary']} | "
            f"{fmt(g['primary_max'])} | {fmt(g['primary_mean'])} | "
            f"{fmt(g['primary_min'])} | {g['n_rows']} |"
        )

    L.append("\n## Best configurations\n")
    for gid in sorted(summary["per_group"]):
        g = summary["per_group"][gid]
        L.append(f"\n### Group {gid}: {g['name']} (primary = {g['primary']})\n")
        bc = g["best_config"]
        L.append(f"- **{g['primary']} = {fmt(bc['primary_value'])}** "
                 f"(config_id = `{bc['config_id']}`)")
        if bc["secondary"]:
            sec = ", ".join(f"{k} = {fmt(v)}" for k, v in bc["secondary"].items())
            L.append(f"- Secondary metrics at the best config: {sec}")
        if bc["params"]:
            L.append(f"- Varied parameter values:")
            for p, v in bc["params"].items():
                L.append(f"  - `{p}` = `{v}`")
        # Parameter effects
        eff = g["parameter_effects"]
        if eff:
            L.append(f"\n**Parameter effects on {g['primary']} (marginal means, "
                     f"sorted by effect size):**\n")
            L.append("| Parameter | Best level | Best mean | Worst level | Worst mean | Range |")
            L.append("|-----------|-----------|----------:|-------------|----------:|------:|")
            for e in eff:
                L.append(
                    f"| `{e['param']}` | `{e['best_level']}` | "
                    f"{fmt(e['best_mean'])} | `{e['worst_level']}` | "
                    f"{fmt(e['worst_mean'])} | {fmt(e['range'])} |"
                )

    fig = summary["figure_inputs"]

    L.append("\n## Pre-computed inputs for Phase 2 figures\n")

    L.append("\n### Figure 1 — LLM model comparison (Group 8)\n")
    L.append("| Model | n | faithfulness (mean [95% CI]) | well_formedness | citation_precision | citation_recall | refusal_accuracy |")
    L.append("|-------|---:|------------------------------|-----------------|--------------------|-----------------|------------------|")
    for entry in fig["g8_model_panel"]:
        m = entry["metrics"]
        def cell(name):
            x = m[name]
            return f"{fmt(x['mean'])} [{fmt(x['ci_lo'])}, {fmt(x['ci_hi'])}]"
        L.append(
            f"| {entry['llm_model']} | {entry['n_configs']} | {cell('faithfulness')} | "
            f"{cell('well_formedness')} | {cell('citation_precision')} | "
            f"{cell('citation_recall')} | {cell('refusal_accuracy')} |"
        )

    L.append("\n### Figure 2 — Context capacity vs faithfulness (Groups 2 + 10)\n")
    L.append("| Source | Model | k | context_sources | per_source_text_cap | n | faithfulness mean ± SEM |")
    L.append("|--------|-------|--:|----------------:|--------------------:|--:|------------------------|")
    for c in fig["g2_g10_context_capacity"]:
        L.append(
            f"| {c['source']} | {c['llm_model']} | {c['k']} | "
            f"{c['context_sources']} | {c['per_source_text_cap']} | "
            f"{c['n']} | {fmt(c['faithfulness_mean'])} ± {fmt(c['faithfulness_sem'])} |"
        )

    L.append("\n### Figure 3 — Prompt variant comparison (Group 8)\n")
    L.append("| Prompt variant | n | faithfulness | well_formedness | citation_precision | citation_recall | uncited_rate |")
    L.append("|----------------|--:|-------------:|----------------:|-------------------:|----------------:|-------------:|")
    for entry in fig["g8_prompt_variant"]:
        m = entry["metrics"]
        L.append(
            f"| {entry['prompt_variant']} | {entry['n_configs']} | "
            f"{fmt(m['faithfulness']['mean'])} | "
            f"{fmt(m['well_formedness']['mean'])} | "
            f"{fmt(m['citation_precision']['mean'])} | "
            f"{fmt(m['citation_recall']['mean'])} | "
            f"{fmt(m['uncited_rate']['mean'])} |"
        )

    L.append("\n### Figure 4 — Quality-latency Pareto frontier (Groups 8 + 10)\n")
    pf = fig["pareto"]
    L.append(f"- {pf['n_points']} candidate points, "
             f"{pf['n_frontier']} on the Pareto frontier.")
    L.append("\n**Frontier points (latency ascending):**\n")
    L.append("| latency_ms | faithfulness | model | prompt | k_ctx | k | source |")
    L.append("|-----------:|-------------:|-------|--------|------:|--:|--------|")
    for p in pf["frontier"]:
        L.append(
            f"| {fmt(p['time_per_query_generation_ms'], '.1f')} | "
            f"{fmt(p['faithfulness'])} | {p['llm_model']} | "
            f"{p['prompt_variant'] or ''} | {p['context_sources']} | "
            f"{p['k']} | {p['source']} |"
        )

    L.append("\n### Figure 5 — End-to-end faithfulness heatmap (Group 10)\n")
    hm = fig["g10_heatmap"]
    L.append(f"Rows: `{hm['row_param']}`  ·  Cols: `{hm['col_param']}`  ·  "
             f"Metric: `{hm['metric']}`\n")
    header = "| " + hm["row_param"] + " | " + " | ".join(str(c) for c in hm["col_levels"]) + " |"
    sep = "|" + "---|" * (len(hm["col_levels"]) + 1)
    L.append(header)
    L.append(sep)
    for rkey, line in zip(hm["row_levels"], hm["cells"]):
        cells_md = " | ".join(
            f"{fmt(c['mean'])} (n={c['n']})" if c["mean"] is not None else "n/a"
            for c in line
        )
        L.append(f"| {rkey} | {cells_md} |")

    L.append("")
    return "\n".join(L)


def main():
    summary = {"per_group": {}, "figure_inputs": {}}

    group_data: dict[int, tuple[list[dict], list[str]]] = {}

    for gid, (name, _) in GROUP_FILES.items():
        rows, fields = read_group(gid)
        group_data[gid] = (rows, fields)

        primary = PRIMARY[gid]
        params = varied_params(rows, fields)
        bc = best_row(rows, primary)
        secondary_metrics = [m for m in METRIC_COLS if m != primary and m in fields]

        primary_vals = [to_float(r.get(primary)) for r in rows]
        primary_vals = [v for v in primary_vals if v is not None]

        summary["per_group"][gid] = {
            "name": name,
            "primary": primary,
            "n_rows": len(rows),
            "primary_min": min(primary_vals) if primary_vals else None,
            "primary_max": max(primary_vals) if primary_vals else None,
            "primary_mean": statistics.fmean(primary_vals) if primary_vals else None,
            "varied_params": params,
            "best_config": {
                "config_id": bc.get("config_id"),
                "primary_value": to_float(bc.get(primary)),
                "params": {p: bc.get(p) for p in params},
                "secondary": {m: to_float(bc.get(m)) for m in secondary_metrics
                              if to_float(bc.get(m)) is not None},
            },
            "parameter_effects": parameter_effects(rows, primary, params),
        }

    g2_rows, _ = group_data[2]
    g8_rows, _ = group_data[8]
    g10_rows, _ = group_data[10]

    summary["figure_inputs"]["g8_model_panel"] = per_model_panel(g8_rows)
    summary["figure_inputs"]["g2_g10_context_capacity"] = context_capacity_table(g2_rows, g10_rows)
    summary["figure_inputs"]["g8_prompt_variant"] = prompt_variant_table(g8_rows)

    pareto_g8_g10 = pareto_frontier(
        [{**r, "_src": "g8"} for r in g8_rows] + [{**r, "_src": "g10"} for r in g10_rows],
        "g8+g10",
    )
    summary["figure_inputs"]["pareto"] = {
        "n_points": len(pareto_g8_g10["all_points"]),
        "n_frontier": len(pareto_g8_g10["frontier"]),
        "all_points": pareto_g8_g10["all_points"],
        "frontier": pareto_g8_g10["frontier"],
    }

    summary["figure_inputs"]["g10_heatmap"] = heatmap_cells(
        g10_rows, row_param="llm_model", col_param="context_sources", metric="faithfulness"
    )

    json_path = SWEEP_DIR / "sweep_findings.json"
    md_path = SWEEP_DIR / "SWEEP_FINDINGS.md"

    with json_path.open("w") as fh:
        json.dump(summary, fh, indent=2, default=lambda o: None)

    with md_path.open("w") as fh:
        fh.write(render_markdown(summary))

    print(f"Wrote {json_path.relative_to(SWEEP_DIR.parent)}")
    print(f"Wrote {md_path.relative_to(SWEEP_DIR.parent)}")
    print()
    print("Summary:")
    for gid in sorted(summary["per_group"]):
        g = summary["per_group"][gid]
        print(
            f"  group {gid:>2d} ({g['name']:25s}): "
            f"best {g['primary']}={fmt(g['primary_max'])}, "
            f"mean={fmt(g['primary_mean'])}, n={g['n_rows']}"
        )


if __name__ == "__main__":
    main()
