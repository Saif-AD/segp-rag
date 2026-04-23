#!/bin/bash
# HTC cluster: vLLM in-job + smoke_llm_backends (Ollama optional).
# Submit: sbatch eval/arc/run_llm_backend_smoke.slurm
#
#SBATCH --clusters=htc
#SBATCH --partition=long
#SBATCH --account=engs-glass
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --job-name=llm-backend-smoke
#SBATCH --output=/data/engs-glass/engs2950/slurm-logs/llm-backend-smoke-%j.out
#SBATCH --error=/data/engs-glass/engs2950/slurm-logs/llm-backend-smoke-%j.err
# (avoid ~/logs quota; project disk)

set -euo pipefail

ROOT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$ROOT_DIR"
mkdir -p logs
_log() { echo "$@"; }

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-/data/engs-glass/engs2950/conda-envs/rag-segp}"
VLLM_PORT="${VLLM_PORT:-8009}"
VLLM_HF_MODEL="${VLLM_HF_MODEL:-TinyLlama/TinyLlama-1.1B-Chat-v1.0}"
VLLM_URL="http://127.0.0.1:${VLLM_PORT}/v1"
export VLLM_URL
export VLLM_HF_MODEL

_log "=== SMOKE_START $(date -Is) job=${SLURM_JOB_ID:-} root=$ROOT_DIR ==="

if [[ -f "/apps/system/easybuild/software/Anaconda3/2022.05/etc/profile.d/conda.sh" ]]; then
  source "/apps/system/easybuild/software/Anaconda3/2022.05/etc/profile.d/conda.sh"
else
  source "$(conda info --base)/etc/profile.d/conda.sh"
fi
conda activate "$CONDA_ENV_PREFIX"

PY="${CONDA_ENV_PREFIX}/bin/python"
if [[ ! -x "$PY" ]]; then
  _log "ERROR: expected python at $PY"
  exit 1
fi

_log "Node: $(hostname)"
_log "Python: $PY"
_log "$("$PY" --version)"
_log "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
if command -v nvidia-smi &>/dev/null; then
  nvidia-smi 2>&1 || true
fi

cleanup() {
  if [[ -n "${VLLM_PID:-}" ]] && kill -0 "$VLLM_PID" 2>/dev/null; then
    _log "Stopping vLLM pid=$VLLM_PID"
    kill "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

if [[ "${SKIP_OLLAMA:-0}" != "1" ]] && command -v ollama &>/dev/null; then
  _log "Pulling Ollama model ${OLLAMA_MODEL:-llama3.2:3b} (if not cached)..."
  ollama pull "${OLLAMA_MODEL:-llama3.2:3b}" || true
else
  _log "Ollama skipped or not found (SKIP_OLLAMA=${SKIP_OLLAMA:-0})"
fi

if [[ "${SKIP_VLLM:-0}" != "1" ]]; then
  if "$PY" -c "import vllm" 2>/dev/null; then
    _log "Starting vLLM server on ${VLLM_URL} model=${VLLM_HF_MODEL} ..."
    T_VLLM_START=$(date +%s)
    "$PY" -m vllm.entrypoints.openai.api_server \
      --model "$VLLM_HF_MODEL" \
      --host 127.0.0.1 \
      --port "$VLLM_PORT" \
      --dtype auto \
      &
    VLLM_PID=$!
    _log "vLLM pid=$VLLM_PID"

    READY=0
    for _ in $(seq 1 120); do
      code=$(curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:${VLLM_PORT}/v1/models" || true)
      if [[ "$code" == "200" ]]; then
        READY=1
        break
      fi
      sleep 5
    done
    T_VLLM_READY=$(date +%s)
    if [[ "$READY" -eq 1 ]]; then
      _log "vLLM ready in $((T_VLLM_READY - T_VLLM_START))s"
    else
      _log "WARNING: vLLM did not respond on /v1/models in time; benchmarks may fail."
    fi
  else
    _log "SKIP_VLLM: Python package vllm not installed in this env."
    export SKIP_VLLM=1
  fi
fi

_log "--- Running smoke_llm_backends.py ---"
ONLY=both
if [[ "${SKIP_VLLM:-0}" == "1" ]] && [[ "${SKIP_OLLAMA:-0}" == "1" ]]; then
  _log "Both skipped; nothing to run."
  exit 0
fi
if [[ "${SKIP_VLLM:-0}" == "1" ]]; then ONLY=ollama; fi
if [[ "${SKIP_OLLAMA:-0}" == "1" ]]; then ONLY=vllm; fi

"$PY" eval/arc/smoke_llm_backends.py \
  --only "$ONLY" \
  --vllm-url "$VLLM_URL" \
  --vllm-hf-model "$VLLM_HF_MODEL" \
  --ollama-model "${OLLAMA_MODEL:-llama3.2:3b}"

_log "Done."
