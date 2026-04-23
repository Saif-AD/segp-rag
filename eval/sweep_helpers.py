"""
Shared infrastructure for hyperparameter sweep scripts.

Provides grid generation, evaluation wrappers with wall-clock timing,
CSV I/O with file locking, and variant functions for query expansion,
scope detection, and prompt templates.
"""

from __future__ import annotations

import csv
import fcntl
import itertools
import json
import os
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import faiss
import numpy as np

_EVAL_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _EVAL_DIR.parent
SWEEP_RESULTS_DIR = _EVAL_DIR / "sweep_results"
INDEX_CACHE_DIR = SWEEP_RESULTS_DIR / "index_cache"

sys.path.insert(0, str(_PROJECT_ROOT / "src"))
sys.path.insert(0, str(_PROJECT_ROOT / "tests"))
sys.path.insert(0, str(_EVAL_DIR))

from helpers import (  # noqa: E402
    build_chunks,
    build_faiss_index,
    search_configurable,
    search_baseline,
    is_relevant,
    count_relevant_in_corpus,
    SECTIONS_JSONL,
    EVAL_SET_PATH,
)
from metrics import (  # noqa: E402
    reciprocal_rank,
    precision_at_k,
    recall_at_k,
    average_precision,
    ndcg_at_k,
    hit_at_k,
    scope_contamination_rate,
    scope_precision,
    faithfulness_fragment_recall,
    citation_precision,
    citation_recall,
    citation_density,
    uncited_sentence_rate,
    answer_well_formed,
    is_refusal,
    refusal_accuracy,
)

GLOBAL_CSV = SWEEP_RESULTS_DIR / "global_sweep_results.csv"

RETRIEVAL_METRIC_COLS = [
    "MRR", "MAP", "NDCG_5", "Hit_1", "Hit_3", "Hit_5",
    "P_5", "R_5", "scope_contamination", "scope_precision",
]
GENERATION_METRIC_COLS = [
    "faithfulness", "citation_precision", "citation_recall",
    "citation_density", "uncited_rate", "well_formedness", "refusal_accuracy",
]
TIMING_COLS = [
    "time_indexing_s", "time_retrieval_s", "time_generation_s",
    "time_extractive_s", "time_total_s",
    "time_per_query_retrieval_ms", "time_per_query_generation_ms",
]
PARAM_COLS = [
    "chunk_size", "overlap", "embedding_model", "normalize", "index_type",
    "k", "use_expansion", "expansion_variant", "use_heading_bias",
    "heading_multiplier", "bias_profile", "marking_mag", "alloc_mag", "tech_mag",
    "use_scope_filter", "scope_min_count", "wide_fetch_multiplier",
    "context_sources", "per_source_text_cap", "llm_model", "llm_backend", "prompt_variant",
    "max_retries", "max_sentences", "max_chunks", "min_sentence_length",
    "diversity_threshold",
]
ALL_CSV_COLS = (
    ["group_id", "group_name", "config_id", "timestamp"]
    + PARAM_COLS
    + RETRIEVAL_METRIC_COLS
    + GENERATION_METRIC_COLS
    + TIMING_COLS
)

# Common reference defaults for all sweep rows. Group-specific defaults below
# override these so unchanged parameters are still recorded explicitly.
COMMON_PARAM_DEFAULTS: Dict[str, Any] = {
    "chunk_size": 350,
    "overlap": 50,
    "embedding_model": "all-MiniLM-L12-v2",
    "normalize": True,
    "index_type": "flat_ip",
    "k": 5,
    "use_expansion": True,
    "expansion_variant": "default",
    "use_heading_bias": True,
    "heading_multiplier": 1.0,
    "bias_profile": "default",
    "marking_mag": 0.06,
    "alloc_mag": 0.04,
    "tech_mag": 0.03,
    "use_scope_filter": True,
    "scope_min_count": 2,
    "wide_fetch_multiplier": 2,
    "context_sources": 4,
    "per_source_text_cap": 1200,
    "llm_model": "llama3.2:3b",
    "llm_backend": "ollama",
    "prompt_variant": "standard",
    "max_retries": 1,
    "max_sentences": 5,
    "max_chunks": 2,
    "min_sentence_length": 30,
    "diversity_threshold": 0.01,
}

# Per-group fixed references. Varied parameters in config_out still overwrite.
GROUP_PARAM_DEFAULTS: Dict[int, Dict[str, Any]] = {
    1: {"k": 5},
    2: {"overlap": 50},
    3: {"chunk_size": 350, "overlap": 50},
    4: {"chunk_size": 350, "overlap": 50, "k": 5, "use_heading_bias": True},
    5: {"chunk_size": 350, "overlap": 50},
    6: {"chunk_size": 350, "overlap": 50, "k": 5},
    7: {"chunk_size": 350, "overlap": 50, "k": 5},
    8: {"chunk_size": 350, "overlap": 50, "k": 5},
    9: {"chunk_size": 350, "overlap": 50, "k": 5},
    10: {"overlap": 50},
}

# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------

@contextmanager
def time_phase(timings: dict, label: str):
    """Context manager that records wall-clock seconds into timings[label]."""
    start = time.perf_counter()
    yield
    timings[label] = time.perf_counter() - start


# ---------------------------------------------------------------------------
# Persistent FAISS index cache
# ---------------------------------------------------------------------------
#
# Indexes are stored on disk keyed by the full indexing configuration:
#   (embedding_model, chunk_size, overlap, normalize, index_type)
#
# Directory layout:
#   eval/sweep_results/index_cache/
#     all-MiniLM-L12-v2__cs350__ov50__normTrue__flat_ip/
#       faiss.index
#       chunks_meta.jsonl
#       build_info.json          ← original build timing + chunk count

def _index_cache_key(
    embedding_model: str,
    chunk_size: int,
    overlap: int,
    normalize: bool = True,
    index_type: str = "flat_ip",
) -> str:
    """Deterministic, human-readable directory name for a cached index."""
    short_model = embedding_model.replace("sentence-transformers/", "")
    return f"{short_model}__cs{chunk_size}__ov{overlap}__norm{normalize}__{index_type}"


def _index_cache_dir(cache_key: str) -> Path:
    return INDEX_CACHE_DIR / cache_key


def get_or_build_index(
    model,
    chunk_size: int = 350,
    overlap: int = 50,
    normalize: bool = True,
    index_type: str = "flat_ip",
    embedding_model_name: str = "",
    sections_path: Path = SECTIONS_JSONL,
) -> Tuple[Any, List[Dict], int, float]:
    """
    Return (faiss_index, meta, n_chunks, indexing_time_s).

    Loads from disk cache if available; otherwise builds, saves, and returns.
    The cache key is derived from the five indexing parameters, so every
    unique combination is stored once and never overwritten.
    """
    if not embedding_model_name:
        embedding_model_name = getattr(model, "model_card_data", {})
        if hasattr(model, "_model_card_text"):
            embedding_model_name = ""
        # Fallback: try the model's known attribute
        try:
            embedding_model_name = model.tokenizer.name_or_path
        except Exception:
            embedding_model_name = "unknown_model"

    actual_overlap = min(overlap, chunk_size - 1)
    cache_key = _index_cache_key(
        embedding_model_name, chunk_size, actual_overlap, normalize, index_type,
    )
    cache_dir = _index_cache_dir(cache_key)
    faiss_path = cache_dir / "faiss.index"
    meta_path = cache_dir / "chunks_meta.jsonl"
    info_path = cache_dir / "build_info.json"

    # --- Try loading from cache ---
    if faiss_path.exists() and meta_path.exists():
        t0 = time.perf_counter()
        index = faiss.read_index(str(faiss_path))
        meta: List[Dict] = []
        with meta_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    meta.append(json.loads(line))
        load_time = time.perf_counter() - t0
        n_chunks = len(meta)
        print(f"    [cache HIT] {cache_key}  ({n_chunks} chunks, loaded in {load_time:.1f}s)")
        return index, meta, n_chunks, load_time

    # --- Build fresh ---
    print(f"    [cache MISS] Building {cache_key} ...")
    t0 = time.perf_counter()
    chunks = build_chunks(sections_path, chunk_size, actual_overlap)
    index, meta = build_faiss_index(
        chunks, model, normalize=normalize, index_type=index_type,
    )
    build_time = time.perf_counter() - t0
    n_chunks = len(meta)

    # --- Save to cache ---
    cache_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(faiss_path))
    with meta_path.open("w", encoding="utf-8") as f:
        for m in meta:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    with info_path.open("w", encoding="utf-8") as f:
        json.dump({
            "embedding_model": embedding_model_name,
            "chunk_size": chunk_size,
            "overlap": actual_overlap,
            "normalize": normalize,
            "index_type": index_type,
            "n_chunks": n_chunks,
            "build_time_s": round(build_time, 2),
            "built_at": datetime.now(timezone.utc).isoformat(),
        }, f, indent=2)
    print(f"    [cache SAVED] {cache_key}  ({n_chunks} chunks, built in {build_time:.1f}s)")

    return index, meta, n_chunks, build_time


# ---------------------------------------------------------------------------
# Grid generation & sharding
# ---------------------------------------------------------------------------

def generate_grid(param_dict: Dict[str, list]) -> List[Dict[str, Any]]:
    """Cartesian product of all parameter values."""
    keys = list(param_dict.keys())
    values = list(param_dict.values())
    return [dict(zip(keys, combo)) for combo in itertools.product(*values)]


def shard_grid(grid: List[dict], shard_id: int, num_shards: int) -> List[dict]:
    """Return the shard_id-th slice of a grid split into num_shards."""
    return [g for i, g in enumerate(grid) if i % num_shards == shard_id]


def add_sweep_args(parser):
    """Add standard --dry-run / --subset / --shard-id / --num-shards / --llm-backend flags."""
    parser.add_argument("--dry-run", action="store_true",
                        help="Print grid size and exit")
    parser.add_argument("--subset", type=int, default=None,
                        help="Run only first N permutations")
    parser.add_argument("--shard-id", type=int, default=0,
                        help="This worker's shard index (0-based)")
    parser.add_argument("--num-shards", type=int, default=1,
                        help="Total number of shards")
    parser.add_argument("--llm-backend", choices=["ollama", "vllm"], default="ollama",
                        help="LLM inference backend (default: ollama)")
    parser.add_argument("--vllm-url", type=str, default="http://localhost:8000/v1",
                        help="vLLM OpenAI-compatible API base URL (default: http://localhost:8000/v1)")
    parser.add_argument("--n-eval-queries", type=int, default=None,
                        help="Use only first N eval items per config (default: all). Use for quick runs.")
    parser.add_argument("--llm-model-filter", type=str, default=None,
                        help="Only run configs whose llm_model matches this value (e.g. 'llama3.1:8b'). "
                             "Useful when vLLM serves one model at a time.")
    parser.add_argument("--skip", type=int, default=0,
                        help="Skip first N configs (resume from where a previous run left off)")


def apply_sweep_args(grid: List[dict], args) -> List[dict]:
    """Apply sharding and subset limits from parsed args.

    Assigns ``_sweep_global_idx`` (0..N-1 on the full grid) so concurrent
    workers (Slurm array tasks and/or per-GPU subprocesses) write unique
    ``config_id`` rows to the group CSV.

    If the environment sets ``SWEEP_SUB_SHARD_TOTAL`` > 1 (with
    ``SWEEP_SUB_SHARD_ID``), the grid is split again among local GPU workers
    after the Slurm ``--shard-id`` / ``--num-shards`` slice.
    """
    for i, g in enumerate(grid):
        g["_sweep_global_idx"] = i
    grid = shard_grid(grid, args.shard_id, args.num_shards)
    sub_tot = int(os.environ.get("SWEEP_SUB_SHARD_TOTAL", "1"))
    sub_id = int(os.environ.get("SWEEP_SUB_SHARD_ID", "0"))
    if sub_tot > 1:
        grid = shard_grid(grid, sub_id, sub_tot)
    if args.subset is not None:
        grid = grid[:args.subset]
    skip = getattr(args, "skip", 0)
    if skip:
        grid = grid[skip:]
    model_filter = getattr(args, "llm_model_filter", None)
    if model_filter:
        grid = [g for g in grid if g.get("llm_model") == model_filter]
    return grid


def run_sweep_with_multi_gpu_subprocesses(script_path: Path) -> None:
    """Use all GPUs in this Slurm step via one subprocess per device.

    Mirrors ``sweep_dispatch._launch_worker``: each child gets
    ``CUDA_VISIBLE_DEVICES`` pinned to a single GPU and a disjoint slice of the
    current Slurm shard (``SWEEP_SUB_SHARD_*``).

    If this process sees only one CUDA device (typical child), or CPU-only,
    returns immediately. If it spawned children, calls ``sys.exit`` with the
    worst subprocess return code.
    """
    if os.environ.get("SWEEP_CUDA_SUBWORKER") == "1":
        return
    try:
        import torch
    except ImportError:
        return
    if not torch.cuda.is_available():
        return
    n = torch.cuda.device_count()
    if n <= 1:
        return

    script_path = Path(script_path).resolve()
    argv = [sys.executable, "-u", str(script_path), *sys.argv[1:]]
    max_rc = 0
    for i in range(n):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(i)
        env["SWEEP_CUDA_SUBWORKER"] = "1"
        env["SWEEP_SUB_SHARD_ID"] = str(i)
        env["SWEEP_SUB_SHARD_TOTAL"] = str(n)
        proc = subprocess.run(argv, env=env)
        max_rc = max(max_rc, proc.returncode or 0)
    sys.exit(max_rc)


# ---------------------------------------------------------------------------
# Eval-set loading
# ---------------------------------------------------------------------------

def load_eval_items(path: Path = EVAL_SET_PATH, max_items: Optional[int] = None) -> List[Dict]:
    items = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
                if max_items is not None and len(items) >= max_items:
                    break
    return items


# ---------------------------------------------------------------------------
# Retrieval evaluation
# ---------------------------------------------------------------------------

def evaluate_retrieval(
    eval_items: List[Dict],
    model,
    index,
    meta: List[Dict],
    k: int = 5,
    **search_kwargs,
) -> Dict[str, float]:
    """Run retrieval on all answerable items, return aggregate metrics + timing."""
    answerable = [it for it in eval_items if not it.get("unanswerable", False)]
    n = len(answerable)
    if n == 0:
        return {}

    rr, ap, recall, prec, ndcg = [], [], [], [], []
    all_flags: List[List[bool]] = []
    contam, sprec = [], []
    n_scoped = 0
    timings: Dict[str, float] = {}

    eval_k = max(k, 5)

    with time_phase(timings, "time_retrieval_s"):
        for item in answerable:
            retrieved = search_configurable(
                item["query"], model, index, meta, k=eval_k, **search_kwargs,
            )
            relevant_flags = [is_relevant(m, item) for _, m in retrieved]
            all_flags.append(relevant_flags)
            total_relevant = max(count_relevant_in_corpus(meta, item), 1)

            graded = []
            for _, m in retrieved:
                src = m.get("source_file", "").lower()
                expected_sources = [s.lower() for s in item.get("expected_sources", [])]
                source_match = any(es in src for es in expected_sources)
                if is_relevant(m, item):
                    graded.append(2.0)
                elif source_match:
                    graded.append(1.0)
                else:
                    graded.append(0.0)

            rr.append(reciprocal_rank(relevant_flags))
            ap.append(average_precision(relevant_flags))
            recall.append(recall_at_k(relevant_flags, k, total_relevant))
            prec.append(precision_at_k(relevant_flags, k))
            ndcg.append(ndcg_at_k(graded, k))

            scope = item.get("scope", "general")
            if scope in ("sgp", "mgp"):
                n_scoped += 1
                sources = [m.get("source_file", "") for _, m in retrieved]
                contam.append(scope_contamination_rate(sources, scope))
                sprec.append(scope_precision([m for _, m in retrieved], scope))

    hit1 = sum(1 for f in all_flags if hit_at_k(f, 1))
    hit3 = sum(1 for f in all_flags if hit_at_k(f, 3))
    hit5 = sum(1 for f in all_flags if hit_at_k(f, min(k, 5)))

    retr_time = timings["time_retrieval_s"]
    metrics = {
        "MRR": sum(rr) / n,
        "MAP": sum(ap) / n,
        "NDCG_5": sum(ndcg) / n,
        "Hit_1": hit1 / n,
        "Hit_3": hit3 / n,
        "Hit_5": hit5 / n,
        "P_5": sum(prec) / n,
        "R_5": sum(recall) / n,
        "scope_contamination": (sum(contam) / n_scoped) if n_scoped else 0.0,
        "scope_precision": (sum(sprec) / n_scoped) if n_scoped else 1.0,
        "time_retrieval_s": retr_time,
        "time_per_query_retrieval_ms": (retr_time / n) * 1000 if n else 0,
    }
    return metrics


# ---------------------------------------------------------------------------
# LLM generation backends: Ollama & vLLM
# ---------------------------------------------------------------------------

LLM_BACKENDS = ("ollama", "vllm")


def ollama_generate(prompt: str, model: str = "llama3.2:3b", timeout_s: int = 240) -> str:
    try:
        p = subprocess.run(
            ["ollama", "run", model],
            input=prompt, capture_output=True, timeout=timeout_s,
            encoding="utf-8", errors="replace",
        )
        if p.returncode != 0:
            return f"[GENERATION_ERROR: {p.stderr.strip()[:200]}]"
        return (p.stdout or "").strip()
    except subprocess.TimeoutExpired:
        return "[GENERATION_ERROR: timeout]"
    except FileNotFoundError:
        return "[GENERATION_ERROR: ollama not found]"


def vllm_generate(
    prompt: str,
    model: str = "meta-llama/Llama-3.2-3B-Instruct",
    base_url: str = "http://localhost:8000/v1",
    timeout_s: int = 240,
) -> str:
    """Call a vLLM-served model via its OpenAI-compatible API."""
    import urllib.request
    import urllib.error

    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 512,
        "temperature": 0.1,
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return body["choices"][0]["message"]["content"].strip()
    except urllib.error.URLError as exc:
        return f"[GENERATION_ERROR: vllm connection failed — {exc.reason}]"
    except Exception as exc:
        return f"[GENERATION_ERROR: vllm — {str(exc)[:200]}]"


# Mapping of Ollama model names → vLLM HuggingFace model IDs.
# Extend as needed; fall back to the raw name if not listed.
OLLAMA_TO_VLLM_MODEL = {
    "llama3.2:3b":     "meta-llama/Llama-3.2-3B-Instruct",
    "llama3.1:8b":     "meta-llama/Llama-3.1-8B-Instruct",
    "gemma2:9b":       "google/gemma-2-9b-it",
    "mistral:7b":      "mistralai/Mistral-7B-Instruct-v0.3",
}


def llm_generate(
    prompt: str,
    model: str = "llama3.2:3b",
    backend: str = "ollama",
    vllm_base_url: str = "http://localhost:8000/v1",
    timeout_s: int = 240,
) -> str:
    """Unified generation dispatch — routes to Ollama or vLLM."""
    if backend == "vllm":
        vllm_model = OLLAMA_TO_VLLM_MODEL.get(model, model)
        return vllm_generate(prompt, model=vllm_model,
                             base_url=vllm_base_url, timeout_s=timeout_s)
    return ollama_generate(prompt, model=model, timeout_s=timeout_s)


def build_gen_prompt(query: str, retrieved: List[Tuple[float, Dict]],
                     per_source_cap: int = 1200) -> Tuple[str, List[str]]:
    """Build the standard generation prompt with [S#] citations."""
    context_blocks, sources = [], []
    for i, (_, m) in enumerate(retrieved, start=1):
        tag = f"[S{i}]"
        cite = f'{m["chapter"]} > {m["section"]} > {m["subsection"]} ({m["source_file"]})'
        sources.append(f"{tag} {cite}")
        text = str(m.get("text", "")).strip().replace("\n", " ")[:per_source_cap]
        context_blocks.append(f"{tag} {text}")
    context = "\n\n".join(context_blocks)
    prompt = f"""You are a handbook Q&A assistant.

Core rules:
- Answer using ONLY the information explicitly stated in SOURCES.
- Do NOT invent policies, thresholds, or permissions.
- If SOURCES do not explicitly contain the answer, reply exactly:
I can't find this in the handbook excerpts I retrieved.

Question:
{query}

SOURCES:
{context}

Required output format (MUST follow exactly):
1) Write 2-4 short sentences (no bullet points).
2) EVERY sentence must include at least one citation tag like [S1] or [S2][S4].
3) The FIRST sentence must answer the question directly. AND MUST include at least one citation tag.
4) After the sentences, add exactly one final line:
Sources used: [S#], [S#], ...
5) Do not mention "SOURCES", "excerpts", or internal system behaviour.
6) If you write any sentence without a citation tag, your answer is invalid."
"""
    return prompt, sources


def build_strict_prompt(query: str, context: str) -> str:
    return f"""You are a handbook Q&A assistant.

You MUST answer using ONLY information explicitly stated in SOURCES.
If SOURCES do not explicitly contain the answer, reply exactly:
I can't find this in the handbook excerpts I retrieved.

Question:
{query}

SOURCES:
{context}

Required output format (MUST follow exactly):
1) Write 2-4 short sentences (no bullet points).
2) EVERY sentence MUST include at least one citation tag like [S1] or [S2][S4].
3) The FIRST sentence MUST answer directly. AND MUST include at least one citation tag.
4) After the sentences, add exactly one final line:
Sources used: [S#], [S#], ...
5) Do not include any other text.
6) If you write any sentence without a citation tag, your answer is invalid."
"""


def build_minimal_prompt(query: str, retrieved: List[Tuple[float, Dict]],
                         per_source_cap: int = 1200) -> Tuple[str, List[str]]:
    """Shorter prompt with fewer constraints."""
    context_blocks, sources = [], []
    for i, (_, m) in enumerate(retrieved, start=1):
        tag = f"[S{i}]"
        cite = f'{m["chapter"]} > {m["section"]} ({m["source_file"]})'
        sources.append(f"{tag} {cite}")
        text = str(m.get("text", "")).strip().replace("\n", " ")[:per_source_cap]
        context_blocks.append(f"{tag} {text}")
    context = "\n\n".join(context_blocks)
    prompt = f"""Answer using ONLY the SOURCES below. Cite with [S#] tags.
If you cannot answer, say: I can't find this in the handbook excerpts I retrieved.

Question: {query}

SOURCES:
{context}

Write 2-4 sentences with citations, then: Sources used: [S#], ..."""
    return prompt, sources


PROMPT_BUILDERS = {
    "standard": build_gen_prompt,
    "minimal": build_minimal_prompt,
}


# ---------------------------------------------------------------------------
# Generation evaluation
# ---------------------------------------------------------------------------

def evaluate_generation(
    eval_items: List[Dict],
    model,
    index,
    meta: List[Dict],
    llm_model: str = "llama3.2:3b",
    llm_backend: str = "ollama",
    vllm_base_url: str = "http://localhost:8000/v1",
    k: int = 5,
    context_sources: int = 4,
    per_source_text_cap: int = 1200,
    prompt_variant: str = "standard",
    max_retries: int = 1,
    **search_kwargs,
) -> Dict[str, float]:
    """Run full E2E generation evaluation, return aggregate metrics + timing."""
    n = len(eval_items)
    if n == 0:
        return {}

    timings: Dict[str, float] = {}
    faith_scores, cite_p, cite_r, cite_d, uncited = [], [], [], [], []
    wf_count, ref_correct_count = 0, 0
    gen_time_total = 0.0

    def _gen(prompt: str) -> str:
        return llm_generate(
            prompt, model=llm_model, backend=llm_backend,
            vllm_base_url=vllm_base_url,
        )

    prompt_builder = PROMPT_BUILDERS.get(prompt_variant, build_gen_prompt)

    for item in eval_items:
        is_unanswerable = item.get("unanswerable", False)
        gold_frags = item.get("gold_answer_fragments", [])

        retrieved = search_configurable(
            item["query"], model, index, meta, k=k, **search_kwargs,
        )
        retrieved_for_gen = retrieved[:context_sources]

        relevant_indices = []
        for i, (_, m) in enumerate(retrieved_for_gen, start=1):
            if not is_unanswerable and is_relevant(m, item):
                relevant_indices.append(i)

        prompt, _ = prompt_builder(item["query"], retrieved_for_gen, per_source_text_cap)

        t0 = time.perf_counter()
        answer = _gen(prompt)
        for _retry in range(max_retries):
            if answer_well_formed(answer) or is_unanswerable:
                break
            ctx = "\n\n".join(
                f"[S{i+1}] " + str(m.get("text", "")).strip().replace("\n", " ")[:per_source_text_cap]
                for i, (_, m) in enumerate(retrieved_for_gen)
            )
            answer = _gen(build_strict_prompt(item["query"], ctx))
        gen_time_total += time.perf_counter() - t0

        if answer_well_formed(answer):
            wf_count += 1
        correct, _ = refusal_accuracy(answer, is_unanswerable)
        if correct:
            ref_correct_count += 1

        if not is_unanswerable and not is_refusal(answer):
            faith_scores.append(faithfulness_fragment_recall(answer, gold_frags))
            cite_d.append(citation_density(answer))
            uncited.append(uncited_sentence_rate(answer))
            if relevant_indices:
                cite_p.append(citation_precision(answer, relevant_indices))
                cite_r.append(citation_recall(answer, relevant_indices))

    n_answered = len(faith_scores)
    metrics = {
        "well_formedness": wf_count / n if n else 0,
        "refusal_accuracy": ref_correct_count / n if n else 0,
        "faithfulness": (sum(faith_scores) / n_answered) if n_answered else 0,
        "citation_precision": (sum(cite_p) / len(cite_p)) if cite_p else 0,
        "citation_recall": (sum(cite_r) / len(cite_r)) if cite_r else 0,
        "citation_density": (sum(cite_d) / n_answered) if n_answered else 0,
        "uncited_rate": (sum(uncited) / n_answered) if n_answered else 0,
        "time_generation_s": gen_time_total,
        "time_per_query_generation_ms": (gen_time_total / n) * 1000 if n else 0,
    }
    return metrics


# ---------------------------------------------------------------------------
# Extractive answer evaluation
# ---------------------------------------------------------------------------

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WS_RE = re.compile(r"\s+")


def _split_sentences(text: str, min_length: int = 30) -> List[str]:
    text = _WS_RE.sub(" ", text.strip())
    if not text:
        return []
    sents = _SENT_SPLIT_RE.split(text)
    return [s.strip() for s in sents if len(s.strip()) >= min_length]


def select_extractive_answer(
    query: str,
    retrieved: List[Tuple[float, Dict]],
    model,
    max_sentences: int = 5,
    max_chunks: int = 2,
    min_sentence_length: int = 30,
    diversity_threshold: float = 0.01,
) -> str:
    """Build an extractive answer from retrieved chunks."""
    q_emb = model.encode(query, normalize_embeddings=True).astype("float32")
    candidates: List[Tuple[float, str]] = []

    for _, m in retrieved[:max_chunks]:
        for sent in _split_sentences(m["text"], min_sentence_length):
            s_emb = model.encode(sent, normalize_embeddings=True).astype("float32")
            sim = float(np.dot(q_emb, s_emb))
            candidates.append((sim, sent))

    if not candidates:
        return ""

    candidates.sort(key=lambda x: x[0], reverse=True)
    chosen: List[Tuple[float, str]] = []
    for sim, sent in candidates:
        if any(abs(sim - s2) < diversity_threshold and sent[:60] == t2[:60]
               for s2, t2 in chosen):
            continue
        chosen.append((sim, sent))
        if len(chosen) >= max_sentences:
            break

    return " ".join(s for _, s in chosen)


def evaluate_extractive(
    eval_items: List[Dict],
    model,
    index,
    meta: List[Dict],
    k: int = 5,
    max_sentences: int = 5,
    max_chunks: int = 2,
    min_sentence_length: int = 30,
    diversity_threshold: float = 0.01,
    **search_kwargs,
) -> Dict[str, float]:
    """Evaluate extractive answer quality using gold fragment recall."""
    answerable = [it for it in eval_items if not it.get("unanswerable", False)]
    n = len(answerable)
    if n == 0:
        return {}

    timings: Dict[str, float] = {}
    faith_scores = []

    with time_phase(timings, "time_extractive_s"):
        for item in answerable:
            retrieved = search_configurable(
                item["query"], model, index, meta, k=k, **search_kwargs,
            )
            answer = select_extractive_answer(
                item["query"], retrieved, model,
                max_sentences=max_sentences, max_chunks=max_chunks,
                min_sentence_length=min_sentence_length,
                diversity_threshold=diversity_threshold,
            )
            gold_frags = item.get("gold_answer_fragments", [])
            faith_scores.append(faithfulness_fragment_recall(answer, gold_frags))

    return {
        "faithfulness": sum(faith_scores) / n if n else 0,
        "time_extractive_s": timings.get("time_extractive_s", 0),
    }


# ---------------------------------------------------------------------------
# Query expansion variants
# ---------------------------------------------------------------------------

def expand_none(query: str) -> str:
    return query


def expand_default(query: str) -> str:
    q = query.lower()
    if any(w in q for w in ["allowed", "allow", "use", "javascript", "react",
                             "framework", "language", "technology", "stack"]):
        return query + " allowed technologies technology constraints must be developed entirely with"
    if any(w in q for w in ["mark", "marked", "marking", "assessment", "grade",
                             "redistribution", "correction"]):
        return query + " assessment marking scheme individual mark team mark redistribution correction"
    if any(w in q for w in ["allocate", "allocation", "teams", "team",
                             "formation", "register"]):
        return query + " team allocation team formation register team feedback keats"
    return query


def expand_aggressive(query: str) -> str:
    q = query.lower()
    if any(w in q for w in ["allowed", "allow", "use", "javascript", "react",
                             "framework", "language", "technology", "stack",
                             "tool", "library", "python", "django"]):
        return query + (" allowed technologies technology constraints must be developed"
                        " entirely with programming language framework library tool")
    if any(w in q for w in ["mark", "marked", "marking", "assessment", "grade",
                             "redistribution", "correction", "score", "weight",
                             "percentage", "criteria"]):
        return query + (" assessment marking scheme individual mark team mark"
                        " redistribution correction grade score weight criteria percentage")
    if any(w in q for w in ["allocate", "allocation", "teams", "team",
                             "formation", "register", "group", "member"]):
        return query + (" team allocation team formation register team feedback keats"
                        " group member size preference")
    return query + " handbook project module"


def expand_minimal(query: str) -> str:
    q = query.lower()
    if any(w in q for w in ["mark", "marking", "assessment", "grade"]):
        return query + " marking assessment"
    if any(w in q for w in ["allocate", "allocation", "team"]):
        return query + " team allocation"
    if any(w in q for w in ["allowed", "technology", "framework"]):
        return query + " technology constraints"
    return query


EXPANSION_VARIANTS = {
    "none": expand_none,
    "default": expand_default,
    "aggressive": expand_aggressive,
    "minimal": expand_minimal,
}


# ---------------------------------------------------------------------------
# Scope detection variants
# ---------------------------------------------------------------------------

def detect_scope_default(query: str) -> Optional[str]:
    q = query.lower()
    if "small group project" in q or "small group" in q or re.search(r"\bsgp\b", q):
        return "small"
    if "major group project" in q or "major group" in q or re.search(r"\bmgp\b", q):
        return "major"
    if ("small" in q) and ("project" in q):
        return "small"
    if ("major" in q) and ("project" in q):
        return "major"
    return None


def detect_scope_strict(query: str) -> Optional[str]:
    """Only trigger on exact phrases or abbreviations."""
    q = query.lower()
    if "small group project" in q or re.search(r"\bsgp\b", q):
        return "small"
    if "major group project" in q or re.search(r"\bmgp\b", q):
        return "major"
    return None


def detect_scope_lenient(query: str) -> Optional[str]:
    """Trigger on broader keyword sets."""
    q = query.lower()
    if any(w in q for w in ["small group", "sgp", "small project", "first project"]):
        return "small"
    if any(w in q for w in ["major group", "mgp", "major project", "final project", "big project"]):
        return "major"
    if ("small" in q) and ("project" in q):
        return "small"
    if ("major" in q) and ("project" in q):
        return "major"
    return None


SCOPE_VARIANTS = {
    "default": detect_scope_default,
    "strict": detect_scope_strict,
    "lenient": detect_scope_lenient,
}


# ---------------------------------------------------------------------------
# Bias profiles
# ---------------------------------------------------------------------------

BIAS_PROFILES = {
    "default":       {"marking_mag": 0.06, "alloc_mag": 0.04, "tech_mag": 0.03},
    "uniform":       {"marking_mag": 0.05, "alloc_mag": 0.05, "tech_mag": 0.05},
    "marking_heavy": {"marking_mag": 0.10, "alloc_mag": 0.02, "tech_mag": 0.02},
    "tech_heavy":    {"marking_mag": 0.02, "alloc_mag": 0.02, "tech_mag": 0.08},
}


# ---------------------------------------------------------------------------
# CSV I/O with file locking
# ---------------------------------------------------------------------------

def _ensure_dir(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)


def append_to_csv(row: dict, csv_path: Path):
    """Thread/process-safe CSV append with auto-header creation.
    Header is written only when the file is empty at write time (inside the lock)
    to avoid duplicate headers when multiple workers append concurrently.
    """
    _ensure_dir(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            file_empty = f.tell() == 0
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if file_empty:
                writer.writeheader()
            writer.writerow(row)
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def append_to_global(
    group_id: int,
    group_name: str,
    config_id: int,
    config: dict,
    metrics: dict,
):
    """Normalize and append a result row to the global CSV."""
    config_norm = normalize_param_config(group_id, config)
    row = {col: "" for col in ALL_CSV_COLS}
    row["group_id"] = group_id
    row["group_name"] = group_name
    row["config_id"] = config_id
    row["timestamp"] = datetime.now(timezone.utc).isoformat()
    for k, v in config_norm.items():
        if k in row:
            row[k] = v
    for k, v in metrics.items():
        if k in row:
            row[k] = v
    append_to_csv(row, GLOBAL_CSV)


def normalize_param_config(group_id: int, config: dict) -> Dict[str, Any]:
    """Return a config dict where all PARAM_COLS are populated."""
    norm = {k: COMMON_PARAM_DEFAULTS.get(k, "") for k in PARAM_COLS}
    norm.update(GROUP_PARAM_DEFAULTS.get(group_id, {}))
    for k in PARAM_COLS:
        if k in config and config[k] != "":
            norm[k] = config[k]
    return norm


def write_group_csv(
    group_id: int,
    group_name: str,
    config_id: int,
    config: dict,
    metrics: dict,
    group_csv_path: Path,
):
    """Write to both the per-group CSV and the global CSV."""
    config_norm = normalize_param_config(group_id, config)
    row = {
        "group_id": group_id,
        "group_name": group_name,
        "config_id": config_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    row.update(config_norm)
    # Keep auxiliary non-standard fields (e.g., n_chunks) for group CSVs.
    for k, v in config.items():
        if k not in row:
            row[k] = v
    row.update(metrics)
    append_to_csv(row, group_csv_path)
    append_to_global(group_id, group_name, config_id, config_norm, metrics)
