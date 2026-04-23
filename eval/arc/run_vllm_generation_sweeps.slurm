#!/bin/bash
###############################################################################
# Slurm job: start vLLM from a .sif container, then run generation sweeps
# (Groups 2, 8, 10) one model at a time.
#
# vLLM can only serve one model at a time. This script loops over all 4 models,
# starting/stopping the vLLM server for each, and running the relevant sweep
# configs for that model.
#
# Usage:
#   sbatch eval/arc/run_vllm_generation_sweeps.slurm
#
# Or via the helper:
#   ./eval/arc/submit_vllm_sweeps.sh
###############################################################################
#SBATCH --job-name=rag-vllm-sweep
#SBATCH --clusters=htc
#SBATCH --partition=long
#SBATCH --account=engs-glass
#SBATCH --gres=gpu:1
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/rag-vllm-sweep_%j.out
#SBATCH --error=logs/rag-vllm-sweep_%j.err

set -euo pipefail

###############################################################################
# >>>  CHANGE THIS: path to the vLLM Singularity/Apptainer .sif image  <<<
###############################################################################
VLLM_SIF="${VLLM_SIF:-/data/engs-glass/engs2950/sifs/vllm-openai-latest.sif}"
###############################################################################

VLLM_PORT="${VLLM_PORT:-8009}"
VLLM_URL="http://127.0.0.1:${VLLM_PORT}/v1"
CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-/data/engs-glass/engs2950/conda-envs/rag-segp}"
HF_HOME="${HF_HOME:-/data/engs-glass/engs2950/.cache/huggingface}"

ROOT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$ROOT_DIR"
mkdir -p logs

_log() { echo "[$(date '+%H:%M:%S')] $*"; }

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

# Activate conda for the sweep Python (not for vLLM — that runs inside the .sif)
if [[ -f "/apps/system/easybuild/software/Anaconda3/2022.05/etc/profile.d/conda.sh" ]]; then
  source "/apps/system/easybuild/software/Anaconda3/2022.05/etc/profile.d/conda.sh"
else
  source "$(conda info --base)/etc/profile.d/conda.sh"
fi
conda activate "$CONDA_ENV_PREFIX"
PY="${CONDA_ENV_PREFIX}/bin/python"

_log "Job ${SLURM_JOB_ID:-local} on $(hostname)"
_log "Python: $PY"
_log "SIF: $VLLM_SIF"
_log "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-not set}"
nvidia-smi 2>&1 || true

if [[ ! -f "$VLLM_SIF" ]]; then
  _log "ERROR: .sif not found at $VLLM_SIF"
  _log "Set VLLM_SIF to the correct path and resubmit."
  exit 1
fi

# HuggingFace model IDs matching OLLAMA_TO_VLLM_MODEL in sweep_helpers.py
MODELS=(
  "meta-llama/Llama-3.2-3B-Instruct"
  "meta-llama/Llama-3.1-8B-Instruct"
  "google/gemma-2-9b-it"
  "mistralai/Mistral-7B-Instruct-v0.3"
)

# Corresponding Ollama-style names used in PARAM_GRID
OLLAMA_NAMES=(
  "llama3.2:3b"
  "llama3.1:8b"
  "gemma2:9b"
  "mistral:7b"
)

VLLM_PID=""

cleanup_vllm() {
  if [[ -n "${VLLM_PID}" ]] && kill -0 "$VLLM_PID" 2>/dev/null; then
    _log "Stopping vLLM server (pid=$VLLM_PID)..."
    kill "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
    VLLM_PID=""
    sleep 5
  fi
}
trap cleanup_vllm EXIT

start_vllm() {
  local hf_model="$1"
  cleanup_vllm

  _log "Starting vLLM server for $hf_model ..."

  singularity exec --nv \
    --bind "$HF_HOME:/root/.cache/huggingface" \
    --bind "$ROOT_DIR:$ROOT_DIR" \
    "$VLLM_SIF" \
    python3 -m vllm.entrypoints.openai.api_server \
      --model "$hf_model" \
      --host 127.0.0.1 \
      --port "$VLLM_PORT" \
      --dtype auto \
      --max-model-len 4096 \
      --gpu-memory-utilization 0.90 \
    &
  VLLM_PID=$!
  _log "vLLM pid=$VLLM_PID"

  local ready=0
  for i in $(seq 1 120); do
    local code
    code=$(curl -s -o /dev/null -w "%{http_code}" "${VLLM_URL}/models" 2>/dev/null || echo "000")
    if [[ "$code" == "200" ]]; then
      ready=1
      break
    fi
    sleep 5
  done

  if [[ "$ready" -eq 1 ]]; then
    _log "vLLM ready for $hf_model (waited ~$((i*5))s)"
  else
    _log "ERROR: vLLM did not start for $hf_model after 600s. Skipping."
    cleanup_vllm
    return 1
  fi
}

run_group_for_model() {
  local group_id="$1"
  local group_script="$2"
  local ollama_name="$3"

  _log "Running Group $group_id with model=$ollama_name"
  $PY "$group_script" \
    --llm-backend vllm \
    --vllm-url "$VLLM_URL" \
    --llm-model-filter "$ollama_name" \
    || _log "WARNING: Group $group_id returned non-zero exit for $ollama_name"
}

###############################################################################
# Main loop: for each model, start vLLM, run all 3 groups, stop vLLM
###############################################################################

_log "=== Generation sweeps: Groups 2, 8, 10 ==="
_log "Models: ${MODELS[*]}"
_log ""

for idx in "${!MODELS[@]}"; do
  hf_model="${MODELS[$idx]}"
  ollama_name="${OLLAMA_NAMES[$idx]}"
  _log "=========================================="
  _log "MODEL $((idx+1))/${#MODELS[@]}: $hf_model ($ollama_name)"
  _log "=========================================="

  if ! start_vllm "$hf_model"; then
    _log "Skipping $hf_model (server failed to start)"
    continue
  fi

  # Group 8 uses all 4 models
  _log "--- Group 8 (LLM Generation) ---"
  run_group_for_model 8 eval/sweeps/sweep_group8_llm_generation.py "$ollama_name"

  # Groups 2 and 10 only use llama3.2:3b and llama3.1:8b
  if [[ "$ollama_name" == "llama3.2:3b" || "$ollama_name" == "llama3.1:8b" ]]; then
    _log "--- Group 2 (Info Volume) ---"
    run_group_for_model 2 eval/sweeps/sweep_group2_info_volume.py "$ollama_name"

    _log "--- Group 10 (E2E Faithfulness) ---"
    run_group_for_model 10 eval/sweeps/sweep_group10_e2e_faithfulness.py "$ollama_name"
  fi

  cleanup_vllm
  _log "Done with $hf_model"
  _log ""
done

_log "=== ALL MODELS COMPLETE ==="
_log ""

# Validate results
_log "Result validation:"
$PY -c "
import csv
from pathlib import Path
base = Path('eval/sweep_results')
for g, name in [(8,'llm_generation'),(2,'info_volume'),(10,'e2e_faithfulness')]:
    fn = base / f'group{g}_{name}.csv'
    if not fn.exists():
        print(f'  Group {g}: MISSING')
        continue
    rows = []
    with open(fn, newline='') as f:
        for r in csv.DictReader(f):
            if r.get('group_id') == 'group_id': continue
            rows.append(r)
    faith = [float(r.get('faithfulness',0) or 0) for r in rows]
    nonzero = sum(1 for v in faith if v > 0)
    print(f'  Group {g}: {len(rows)} rows, faithfulness>0: {nonzero}/{len(rows)}')
"

_log "Done."
