# RAG Chatbot for the SEGP Handbook

A retrieval-augmented generation (RAG) chatbot over the Software Engineering Group Project (SEGP) handbook at King's College London. Answers questions with citations and refuses when the retrieved evidence is insufficient. Includes a ten-group, 766-configuration ablation sweep and a 165-query evaluation benchmark.

This repository is the public code-only mirror of the final-year dissertation artefact submitted to KCL. Full documentation — system design, methodology, evaluation results, and reproducibility details — is in the accompanying dissertation.

## Distribution notes

This public mirror contains the source code only. For institutional-material reasons:

- The handbook LaTeX sources (`data/raw/handbook/`) are not redistributed here. You must supply them yourself before running the parse-chunk-embed pipeline.
- The processed artefacts (`data/processed/sections.jsonl`, `data/processed/chunks.jsonl`) and the pre-built FAISS index (`index/faiss.index`, `index/chunks_meta.jsonl`) are also omitted because they are derived from the handbook.

The KCL KEATS submission archive (`21210342_code.zip`) is fully self-contained — it ships the handbook sources, the processed artefacts, and the index — and is the canonical reproducibility artefact for assessment.

## Requirements

- Python 3.10
- [Ollama](https://ollama.com) for local LLM serving
- Optional: NVIDIA GPU with CUDA (the retrieval path runs on CPU unchanged)

## Install

```bash
python3.10 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Install Ollama, start the daemon, and pull the default generator:

```bash
# Install Ollama from https://ollama.com/download
ollama serve                 # leave running in one terminal
ollama pull llama3.1:8b      # generator used by the CLI and sweeps
```

## Building the Index

Place the handbook LaTeX sources under `data/raw/handbook/` (with `handbook.tex` as the master document that `\include`s the remaining chapter files), then run:

```bash
python3 src/ingest_latex.py    # LaTeX -> data/processed/sections.jsonl
python3 src/chunk.py           # sections.jsonl -> data/processed/chunks.jsonl
python3 src/embed_index.py     # chunks.jsonl -> index/faiss.index (all-MiniLM-L12-v2)
```

The embed step uses `all-MiniLM-L12-v2` to match the query encoder loaded by the live CLI; rebuilding with a different model requires the CLI to load the same one via `--embed-model`.

## Running the Chatbot

The generative mode defaults to the configuration recommended by the sweep: `all-MiniLM-L12-v2` as the encoder, `llama3.1:8b` as the generator.

```bash
python3 src/chat_llama_cli.py
```

Type a question at the `Query>` prompt; enter `:q` to exit.

Switch models:

```bash
# Switch generator
python3 src/chat_llama_cli.py --llm mistral:7b
python3 src/chat_llama_cli.py --llm llama3.2:3b

# Switch encoder and generator (requires a matching FAISS index)
python3 src/chat_llama_cli.py \
    --embed-model sentence-transformers/all-MiniLM-L6-v2 \
    --llm llama3.1:8b

# List the models evaluated in Groups 7 and 8 of the sweep
python3 src/chat_llama_cli.py --list-models
```

Launch the extractive baseline (no generator; returns top-ranked sentences with citations):

```bash
python3 src/chat_cli.py
```

## Interpreting Outputs

A well-formed generative answer consists of two to four sentences, each containing a `[S1]`/`[S2]` citation tag, followed by a single `Sources used:` line. If retrieval is insufficient, the system emits a fixed refusal string rather than guessing. The validator rejects hybrid refusal-and-answer outputs and falls back to a clean refusal.

If a question targets SGP or MGP explicitly, cited sources should come from the matching scope. Mixed-scope retrieval indicates an ambiguous query or a scope-detection miss — treat such answers with extra caution.

## Running the Evaluation

The 165-query gold benchmark is at `eval/eval_set_gold.jsonl` and is version-controlled. Evaluation requires a built index (see above).

```bash
# Retrieval-only (MRR, Hit@k, Recall@k, NDCG@5, MAP, P@5)
python3 eval/run_retrieval_eval.py

# End-to-end generation (citation precision/recall, faithfulness, well-formedness, refusal, contamination)
python3 eval/run_e2e_eval.py

# BM25 baselines
python3 eval/run_bm25_baseline.py   # retrieval-only
python3 eval/run_bm25_e2e.py        # BM25 + generator end-to-end

# No-retrieval end-to-end baseline
python3 eval/run_norag_e2e.py

# Full ten-group ablation sweep (long-running)
python3 eval/sweep_dispatch.py
```

Individual groups can be run in isolation via `eval/sweeps/sweep_group{N}_*.py`; each driver accepts `--shard-id`/`--num-shards` for distributed execution. Results are appended to `eval/sweep_results/group{N}_*.csv` and to `eval/sweep_results/global_sweep_results.csv`.

## Tests

```bash
pytest
```

Several tests require a built index; they will skip (or fail) on a fresh clone until `src/embed_index.py` has been run.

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
  config.py                    Shared paths and defaults

eval/                          Evaluation harness
  eval_set_gold.jsonl          165-query benchmark with gold annotations
  metrics.py                   Retrieval and generation metric definitions
  run_retrieval_eval.py        Retrieval-only driver
  run_e2e_eval.py              End-to-end driver
  run_bm25_baseline.py         BM25 retrieval baseline
  run_bm25_e2e.py              BM25 + generator end-to-end baseline
  run_norag_e2e.py             No-retrieval end-to-end baseline
  sweep_dispatch.py            Ten-group ablation sweep dispatcher
  sweeps/                      Per-group drivers (Groups 1–10)
  sweep_results/               Per-group and global CSV outputs

data/                          Corpus and processed artefacts (supply locally)
  raw/handbook/                Handbook LaTeX sources (not in this repo)
  processed/                   sections.jsonl, chunks.jsonl (built locally)

index/                         FAISS index and chunk metadata (built locally)
tests/                         Unit tests (pytest)
```

## Notes

- The live CLI applies a strengthened well-formedness guard that emits a clean refusal when both the standard and strict-retry prompts produce malformed output. The evaluation harness uses the pre-patch validator so the reported metrics in the dissertation remain reproducible from the shipped CSVs.
- The project is deliberately constrained to local open-weight models for reproducibility and privacy; commercial hosted LLMs are not supported.

## Citation

This work is the artefact of a King's College London final-year undergraduate project in BSc Computer Science with Management.
