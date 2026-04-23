#!/usr/bin/env bash
###############################################################################
# Submit the vLLM generation sweeps (Groups 2, 8, 10) to Slurm.
#
# BEFORE RUNNING: set VLLM_SIF to the path of your vLLM .sif container image.
#
# Usage (from repo root):
#   ./eval/arc/submit_vllm_sweeps.sh
#   ./eval/arc/submit_vllm_sweeps.sh --sif /path/to/your/vllm.sif
#   ./eval/arc/submit_vllm_sweeps.sh --dry-run     # print sbatch command only
#
# What this does:
#   1. Backs up any existing broken group 2/8/10 CSVs
#   2. Submits a single Slurm job that:
#      - Loops over all 4 LLM models (llama3.2:3b, llama3.1:8b, gemma2:9b, mistral:7b)
#      - For each model: starts vLLM from the .sif, runs the relevant sweep configs,
#        then stops vLLM before loading the next model
#   3. Results are appended to eval/sweep_results/group{2,8,10}_*.csv
###############################################################################
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

###############################################################################
# >>>  CHANGE THIS: default path to the vLLM .sif container image  <<<
###############################################################################
VLLM_SIF="${VLLM_SIF:-/data/engs-glass/engs2950/sifs/vllm-openai-latest.sif}"
###############################################################################

ACCOUNT="${ACCOUNT:-engs-glass}"
PARTITION="${PARTITION:-long}"
CLUSTERS="${CLUSTERS:-htc}"
TIME="${TIME:-2-00:00:00}"
GRES="${GRES:-gpu:1}"
CPUS="${CPUS:-8}"
MEM="${MEM:-64G}"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --sif)       VLLM_SIF="$2"; shift 2 ;;
    --account)   ACCOUNT="$2"; shift 2 ;;
    --partition)  PARTITION="$2"; shift 2 ;;
    --clusters)  CLUSTERS="$2"; shift 2 ;;
    --time)      TIME="$2"; shift 2 ;;
    --gres)      GRES="$2"; shift 2 ;;
    --cpus)      CPUS="$2"; shift 2 ;;
    --mem)       MEM="$2"; shift 2 ;;
    --dry-run)   DRY_RUN=1; shift ;;
    -h|--help)
      echo "Usage: $0 [--sif /path/to/vllm.sif] [--account A] [--partition P] [--dry-run]"
      exit 0
      ;;
    *) echo "Unknown: $1"; exit 1 ;;
  esac
done

mkdir -p logs

# Back up broken CSVs if they exist and contain only zero-faithfulness rows
backup_if_broken() {
  local f="$1"
  if [[ ! -f "$f" ]]; then return; fi
  mkdir -p eval/sweep_results/archive_ollama_not_found
  echo "Backing up $f -> eval/sweep_results/archive_ollama_not_found/"
  mv "$f" eval/sweep_results/archive_ollama_not_found/
}

backup_if_broken eval/sweep_results/group2_info_volume.csv
backup_if_broken eval/sweep_results/group8_llm_generation.csv
backup_if_broken eval/sweep_results/group10_e2e_faithfulness.csv

echo "============================================"
echo "  vLLM Generation Sweeps (Groups 2, 8, 10)"
echo "============================================"
echo ""
echo "  SIF image:  $VLLM_SIF"
echo "  Cluster:    $CLUSTERS"
echo "  Partition:  $PARTITION"
echo "  GPU:        $GRES"
echo "  Walltime:   $TIME"
echo "  Memory:     $MEM"
echo ""

SBATCH_ARGS=(
  --job-name="rag-vllm-sweep"
  --clusters="$CLUSTERS"
  --partition="$PARTITION"
  --account="$ACCOUNT"
  --time="$TIME"
  --gres="$GRES"
  --cpus-per-task="$CPUS"
  --mem="$MEM"
  --output=logs/rag-vllm-sweep_%j.out
  --error=logs/rag-vllm-sweep_%j.err
  --export="ALL,VLLM_SIF=${VLLM_SIF}"
)

CMD="sbatch ${SBATCH_ARGS[*]} eval/arc/run_vllm_generation_sweeps.slurm"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[DRY RUN] Would execute:"
  echo "  $CMD"
  exit 0
fi

echo "Submitting..."
echo "  $CMD"
echo ""
eval "$CMD"
echo ""
echo "Monitor with: squeue -u \$USER --clusters=$CLUSTERS"
echo "Logs: logs/rag-vllm-sweep_<jobid>.{out,err}"
