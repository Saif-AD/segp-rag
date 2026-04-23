# Scope-Aware RAG Chatbot for the SEGP Handbook

Retrieval-augmented generation (RAG) chatbot over the King's College London
Software Engineering Group Project (SEGP) handbook. Answers natural-language
questions with explicit source citations and refuses when the retrieved
evidence is insufficient. Contains a ten-group, 766-configuration ablation
sweep plus a 165-query evaluation benchmark with gold annotations.

Accompanies the dissertation report (submitted separately); see the
**User Guide** appendix for a detailed walk-through.

## Corpus note

The SEGP handbook itself is institutional material and is **not** included
in this repository. Before running the pipeline, place the handbook LaTeX
sources under `data/raw/handbook/`. The processed corpus (`sections.jsonl`,
`chunks.jsonl`) and the FAISS index are regenerated from those sources by
`src/ingest_latex.py`, `src/chunk.py`, and `src/embed_index.py`. The
165-query benchmark at `eval/eval_set_gold.jsonl` and the sweep-output
CSVs under `eval/sweep_results/` are included so that the dissertation's
numerical claims can be verified without rebuilding the index.

## Requirements

- Python 3.10
- [Ollama](https://ollama.com) for local LLM serving
- Optional: NVIDIA GPU with CUDA (the retrieval path runs on CPU unchanged)

## One-Time Setup

```bash
python3.10 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Install Ollama, start the daemon, and pull the default generator:

```bash
ollama serve                 # leave running in one terminal
ollama pull llama3.1:8b      # default generator
```

Place the handbook LaTeX sources under `data/raw/handbook/`, then build the
FAISS index:

```bash
python3 src/ingest_latex.py    # LaTeX -> sections.jsonl
python3 src/chunk.py           # sections.jsonl -> chunks.jsonl
python3 src/embed_index.py     # chunks.jsonl -> index/faiss.index
```

The index is built with `all-MiniLM-L12-v2`; the live CLI and all sweep
runs must use the same encoder (rebuild the index with `--embed-model`
to switch).

## Running the Chatbot

```bash
python3 src/chat_llama_cli.py
```

Defaults: `all-MiniLM-L12-v2` encoder, `llama3.1:8b` generator, scope
filter on, standard prompt. Type a question at the `Query>` prompt;
enter `:q` to exit.

Switch models at the command line:

```bash
python3 src/chat_llama_cli.py --llm mistral:7b
python3 src/chat_llama_cli.py --llm llama3.2:3b
python3 src/chat_llama_cli.py \
    --embed-model sentence-transformers/all-MiniLM-L6-v2 \
    --llm llama3.1:8b
python3 src/chat_llama_cli.py --list-models
```

Launch the extractive baseline (no generator, surfaces top-ranked handbook
sentences with citations):

```bash
python3 src/chat_cli.py
```

## Interpreting Outputs

A well-formed generative answer is two to four sentences, each with at
least one `[S1]`/`[S2]` citation tag, followed by a single `Sources used:`
line. When retrieval is insufficient, the system emits a fixed refusal
rather than guessing; the validator rejects hybrid refusal-and-answer
outputs and falls back to a clean refusal.

If a question targets SGP or MGP explicitly, cited sources should come
from the matching scope. Mixed-scope retrieval signals an ambiguous query
or a scope-detection miss and should be treated with caution.

## Running the Evaluation

The 165-query gold benchmark is at `eval/eval_set_gold.jsonl`.

```bash
# Retrieval-only evaluation: MRR, Hit@k, Recall@k, NDCG@5, MAP, P@5
python3 eval/run_retrieval_eval.py

# End-to-end generative evaluation: citation P/R, faithfulness,
# well-formedness, refusal accuracy, contamination rate
python3 eval/run_e2e_eval.py

# Post-hoc baselines: BM25 retrieval-only, BM25 + generator, no-retrieval
python3 eval/run_bm25_baseline.py
python3 eval/run_bm25_e2e.py
python3 eval/run_norag_e2e.py

# Ten-group ablation sweep (full harness; long-running)
python3 eval/sweep_dispatch.py
python3 eval/dedup_sweep_csvs.py
```

Individual groups can be run in isolation via
`eval/sweeps/sweep_group{N}_*.py`; each driver accepts
`--shard-id`/`--num-shards` for distributed execution. Outputs accumulate
in `eval/sweep_results/group{N}_*.csv` and
`eval/sweep_results/global_sweep_results.csv`.

## Tests

```bash
pytest
```

## Repository Layout

```
src/                           Core pipeline and live CLI
  ingest_latex.py              LaTeX parsing and section extraction
  chunk.py                     Structure-aware chunking with overlap
  embed_index.py               Embedding and FAISS index construction
  retrieve.py                  Baseline retrieval CLI
  chat_cli.py                  Extractive answering CLI
  chat_llama_cli.py            Generative RAG CLI (primary interface)
  llama_ollama.py              Ollama generation wrapper

eval/                          Evaluation harness
  eval_set_gold.jsonl          165-query benchmark with gold annotations
  metrics.py                   Retrieval and generation metric definitions
  significance.py              Bootstrap resampling
  sweep_helpers.py             Shared sweep harness (grid, dedup, dispatch)
  sweeps/                      Ten per-group drivers (Groups 1-10)
  sweep_results/               Per-group and global CSV outputs
  run_bm25_baseline.py         Okapi BM25 retrieval-only baseline
  run_bm25_e2e.py              BM25 + generator end-to-end baseline
  run_norag_e2e.py             Generator-only (no-retrieval) baseline

data/                          Corpus and processed artefacts
  raw/handbook/                LaTeX sources (user-supplied, not included)
  processed/                   sections.jsonl and chunks.jsonl (generated)

index/                         FAISS index and chunk metadata (generated)
tests/                         Unit tests (pytest)
```

## Notes

- The live CLI applies a strengthened well-formedness guard that emits a
  clean refusal when both the standard and strict-retry prompts produce
  malformed output. The evaluation harness uses the pre-patch validator so
  metrics reported in the dissertation remain reproducible from the
  shipped sweep CSVs.
- Hosted commercial LLMs (GPT-4-class) are deliberately unsupported; the
  project is constrained to local open-weight models for reproducibility
  and data-sovereignty.
