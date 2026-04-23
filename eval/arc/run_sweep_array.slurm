#!/bin/bash
#SBATCH --job-name=rag-sweep
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -euo pipefail

ROOT_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
MANIFEST="${MANIFEST:-eval/sweep_results/arc_manifest.tsv}"
LLM_BACKEND="${LLM_BACKEND:-ollama}"
VLLM_URL="${VLLM_URL:-http://localhost:8000/v1}"
SUBSET="${SUBSET:-}"
CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-/data/engs-glass/engs2950/conda-envs/rag-segp}"

cd "$ROOT_DIR"
mkdir -p logs

# Keep math/threaded libs from oversubscribing per task.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

if [[ -f "/apps/system/easybuild/software/Anaconda3/2022.05/etc/profile.d/conda.sh" ]]; then
  source "/apps/system/easybuild/software/Anaconda3/2022.05/etc/profile.d/conda.sh"
else
  source "$(conda info --base)/etc/profile.d/conda.sh"
fi
conda activate "$CONDA_ENV_PREFIX"

if [[ ! -f "$MANIFEST" ]]; then
  echo "Manifest not found: $MANIFEST"
  exit 1
fi

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  echo "SLURM_ARRAY_TASK_ID not set"
  exit 1
fi

LINE_NO=$((SLURM_ARRAY_TASK_ID + 1))
ROW="$(awk -F'\t' -v n="$LINE_NO" 'NR==n {print; exit}' "$MANIFEST")"
if [[ -z "$ROW" ]]; then
  echo "No row for task $SLURM_ARRAY_TASK_ID"
  exit 1
fi

GROUP_ID="$(echo "$ROW" | awk -F'\t' '{print $1}')"
SCRIPT_PATH="$(echo "$ROW" | awk -F'\t' '{print $2}')"
SHARD_ID="$(echo "$ROW" | awk -F'\t' '{print $3}')"
NUM_SHARDS="$(echo "$ROW" | awk -F'\t' '{print $4}')"
PERMS="$(echo "$ROW" | awk -F'\t' '{print $5}')"

echo "Task=$SLURM_ARRAY_TASK_ID group=$GROUP_ID shard=$SHARD_ID/$NUM_SHARDS perms=$PERMS"
echo "Python=$(which python)"

CMD=(python "$SCRIPT_PATH" --shard-id "$SHARD_ID" --num-shards "$NUM_SHARDS" --llm-backend "$LLM_BACKEND")
if [[ "$LLM_BACKEND" == "vllm" ]]; then
  CMD+=(--vllm-url "$VLLM_URL")
fi
if [[ -n "$SUBSET" ]]; then
  CMD+=(--subset "$SUBSET")
fi

echo "Running: ${CMD[*]}"
"${CMD[@]}"
