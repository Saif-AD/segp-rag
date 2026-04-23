#!/usr/bin/env bash
set -euo pipefail

ACCOUNT="engs-glass"
ARC_PARTITION="short"
HTC_PARTITION="long"
ARC_CONCURRENCY=20
HTC_CONCURRENCY=8
AUTO_SCALE=1
ARC_CONCURRENCY_SET=0
HTC_CONCURRENCY_SET=0
LLM_BACKEND="ollama"
VLLM_URL="http://localhost:8000/v1"
CONDA_ENV_PREFIX="/data/engs-glass/engs2950/conda-envs/rag-segp"
ARC_MANIFEST="eval/sweep_results/arc_manifest_retrieval.tsv"
HTC_MANIFEST="eval/sweep_results/arc_manifest_llm.tsv"
ARC_MAX_PER_SHARD=24
HTC_MAX_PER_SHARD=12
SUBSET=""
QOS=""
GRES=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --account) ACCOUNT="$2"; shift 2 ;;
    --arc-partition) ARC_PARTITION="$2"; shift 2 ;;
    --htc-partition) HTC_PARTITION="$2"; shift 2 ;;
    --arc-concurrency) ARC_CONCURRENCY="$2"; ARC_CONCURRENCY_SET=1; shift 2 ;;
    --htc-concurrency) HTC_CONCURRENCY="$2"; HTC_CONCURRENCY_SET=1; shift 2 ;;
    --no-auto-scale) AUTO_SCALE=0; shift 1 ;;
    --llm-backend) LLM_BACKEND="$2"; shift 2 ;;
    --vllm-url) VLLM_URL="$2"; shift 2 ;;
    --subset) SUBSET="$2"; shift 2 ;;
    --qos) QOS="$2"; shift 2 ;;
    --gres) GRES="$2"; shift 2 ;;
    --conda-env-prefix) CONDA_ENV_PREFIX="$2"; shift 2 ;;
    --arc-max-per-shard) ARC_MAX_PER_SHARD="$2"; shift 2 ;;
    --htc-max-per-shard) HTC_MAX_PER_SHARD="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

mkdir -p logs eval/sweep_results

python eval/arc/build_arc_manifest.py \
  --groups 1,3,4,5,6,7,9 \
  --output "$ARC_MANIFEST" \
  --max-per-shard "$ARC_MAX_PER_SHARD"

python eval/arc/build_arc_manifest.py \
  --groups 2,8,10 \
  --output "$HTC_MANIFEST" \
  --max-per-shard "$HTC_MAX_PER_SHARD"

ARC_TASKS=$(($(wc -l < "$ARC_MANIFEST") - 1))
HTC_TASKS=$(($(wc -l < "$HTC_MANIFEST") - 1))

if [[ "$ARC_TASKS" -le 0 || "$HTC_TASKS" -le 0 ]]; then
  echo "Manifest task counts invalid."
  exit 1
fi

partition_nodes() {
  local part="$1"
  sinfo -h -p "$part" -o "%D" | awk '{s+=$1} END {print s+0}'
}

if [[ "$AUTO_SCALE" -eq 1 ]]; then
  ARC_NODES="$(partition_nodes "$ARC_PARTITION")"
  HTC_NODES="$(partition_nodes "$HTC_PARTITION")"

  if [[ "$ARC_CONCURRENCY_SET" -eq 0 ]]; then
    ARC_CONCURRENCY=$((ARC_NODES / 20))
    (( ARC_CONCURRENCY < 2 )) && ARC_CONCURRENCY=2
    (( ARC_CONCURRENCY > 8 )) && ARC_CONCURRENCY=8
  fi
  if [[ "$HTC_CONCURRENCY_SET" -eq 0 ]]; then
    HTC_CONCURRENCY=$((HTC_NODES / 32))
    (( HTC_CONCURRENCY < 1 )) && HTC_CONCURRENCY=1
    (( HTC_CONCURRENCY > 4 )) && HTC_CONCURRENCY=4
  fi
fi

(( ARC_CONCURRENCY > ARC_TASKS )) && ARC_CONCURRENCY="$ARC_TASKS"
(( HTC_CONCURRENCY > HTC_TASKS )) && HTC_CONCURRENCY="$HTC_TASKS"
echo "Concurrency: retrieval=${ARC_CONCURRENCY} llm=${HTC_CONCURRENCY} (auto_scale=${AUTO_SCALE})"

ARC_EXPORT="ALL,MANIFEST=${ARC_MANIFEST},LLM_BACKEND=${LLM_BACKEND},VLLM_URL=${VLLM_URL},CONDA_ENV_PREFIX=${CONDA_ENV_PREFIX}"
HTC_EXPORT="ALL,MANIFEST=${HTC_MANIFEST},LLM_BACKEND=${LLM_BACKEND},VLLM_URL=${VLLM_URL},CONDA_ENV_PREFIX=${CONDA_ENV_PREFIX}"
if [[ -n "$SUBSET" ]]; then
  ARC_EXPORT="${ARC_EXPORT},SUBSET=${SUBSET}"
  HTC_EXPORT="${HTC_EXPORT},SUBSET=${SUBSET}"
fi

ARC_CMD=(sbatch --array="1-${ARC_TASKS}%${ARC_CONCURRENCY}" --partition "$ARC_PARTITION" --account "$ACCOUNT")
# HTC / LLM workloads run on the HTC Slurm cluster (multi-cluster sites).
HTC_CMD=(sbatch --clusters=htc --array="1-${HTC_TASKS}%${HTC_CONCURRENCY}" --partition "$HTC_PARTITION" --account "$ACCOUNT")

if [[ -n "$QOS" ]]; then
  ARC_CMD+=(--qos "$QOS")
  HTC_CMD+=(--qos "$QOS")
fi
if [[ -n "$GRES" ]]; then
  ARC_CMD+=(--gres "$GRES")
  HTC_CMD+=(--gres "$GRES")
fi

ARC_CMD+=(--export "$ARC_EXPORT" eval/arc/run_sweep_array.slurm)
HTC_CMD+=(--export "$HTC_EXPORT" eval/arc/run_sweep_array.slurm)

echo "Submitting retrieval array..."
ARC_SUBMIT="$("${ARC_CMD[@]}")"
echo "$ARC_SUBMIT"

echo "Submitting LLM array..."
HTC_SUBMIT="$("${HTC_CMD[@]}")"
echo "$HTC_SUBMIT"

echo "Done. Monitor with: squeue -u $USER"
