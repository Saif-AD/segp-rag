#!/usr/bin/env python3
"""
Smoke-test Ollama vs vLLM using the same llm_generate() path as sweep_helpers.
Run from repo root: python eval/arc/smoke_llm_backends.py ...
"""
from __future__ import annotations

import argparse
import os
import resource
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from eval.sweep_helpers import llm_generate  # noqa: E402

PROMPT = "Reply with exactly: OK"


def _max_rss_mb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return ru.ru_maxrss / 1024.0


def bench_backend(
    name: str,
    gen: Callable[[str], str],
    n_calls: int = 3,
) -> Dict[str, float]:
    t0 = time.perf_counter()
    first_latency: float | None = None
    for i in range(n_calls):
        t1 = time.perf_counter()
        out = gen(PROMPT)
        t2 = time.perf_counter()
        if i == 0:
            first_latency = t2 - t1
        print(
            f"  [{name}] call {i+1}/{n_calls} in {t2-t1:.2f}s  "
            f"max_rss={_max_rss_mb():.1f} MB  out={out[:80]!r}"
        )
    total = time.perf_counter() - t0
    return {
        "name": name,
        "total_s": total,
        "first_gen_s": first_latency or 0.0,
        "avg_gen_s": total / max(n_calls, 1),
        "max_rss_mb": _max_rss_mb(),
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Smoke-test LLM backends (same API as sweeps)")
    p.add_argument("--ollama-model", default=os.environ.get("OLLAMA_MODEL", "llama3.2:3b"))
    p.add_argument("--vllm-url", default=os.environ.get("VLLM_URL", "http://127.0.0.1:8009/v1"))
    p.add_argument(
        "--vllm-hf-model",
        default=os.environ.get("VLLM_HF_MODEL", "meta-llama/Llama-3.2-3B-Instruct"),
        help="HF model id passed to vLLM server (must match what server loads)",
    )
    p.add_argument("--n-calls", type=int, default=3)
    p.add_argument(
        "--only",
        choices=("ollama", "vllm", "both"),
        default="both",
    )
    args = p.parse_args()

    results: List[Dict[str, float]] = []

    if args.only in ("ollama", "both"):
        print("\n=== Ollama (subprocess `ollama run`, same as sweep_helpers) ===\n")

        def gen_o(txt: str) -> str:
            return llm_generate(
                txt,
                model=args.ollama_model,
                backend="ollama",
                timeout_s=600,
            )

        try:
            r = bench_backend("ollama", gen_o, n_calls=args.n_calls)
            r["backend"] = "ollama"
            results.append(r)
        except Exception as exc:
            print(f"  Ollama bench failed: {exc}")

    if args.only in ("vllm", "both"):
        print("\n=== vLLM (HTTP OpenAI-compatible, same as sweep_helpers) ===\n")

        def gen_v(txt: str) -> str:
            return llm_generate(
                txt,
                model=args.vllm_hf_model,
                backend="vllm",
                vllm_base_url=args.vllm_url.rstrip("/"),
                timeout_s=600,
            )

        try:
            r = bench_backend("vllm", gen_v, n_calls=args.n_calls)
            r["backend"] = "vllm"
            results.append(r)
        except Exception as exc:
            print(f"  vLLM bench failed: {exc}")

    if len(results) >= 2:
        o = next((x for x in results if x.get("backend") == "ollama"), None)
        v = next((x for x in results if x.get("backend") == "vllm"), None)
        if o and v:
            print("\n=== Summary (this Python process only; server memory is separate) ===")
            print(f"  First generation latency: ollama={o['first_gen_s']:.2f}s  vllm={v['first_gen_s']:.2f}s")
            print(f"  Total wall for {args.n_calls} calls: ollama={o['total_s']:.2f}s  vllm={v['total_s']:.2f}s")
            print(f"  Client max RSS: ollama={o['max_rss_mb']:.1f} MB  vllm={v['max_rss_mb']:.1f} MB")
            if o["first_gen_s"] > 0 and v["first_gen_s"] > 0:
                faster = "ollama" if o["first_gen_s"] < v["first_gen_s"] else "vllm"
                print(f"  Faster first response: {faster}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
