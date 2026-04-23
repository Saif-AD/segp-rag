#!/usr/bin/env bash
# Submit eval/arc/run_sweep_dispatch.slurm with common presets.
# Usage (from repo root):
#   ./eval/arc/submit_sweep_dispatch.sh --dry-run-plan
#   ./eval/arc/submit_sweep_dispatch.sh --quick
#   ./eval/arc/submit_sweep_dispatch.sh --full-retrieval
#   ./eval/arc/submit_sweep_dispatch.sh --full-all --partition long --gres gpu:2
#
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

ACCOUNT="${ACCOUNT:-engs-glass}"
# Multi-cluster ARC: set CLUSTERS=htc (or pass --clusters htc) for HTC GPU/long jobs.
CLUSTERS="${CLUSTERS:-}"
PARTITION="${PARTITION:-short}"
# Default: no --gres (ARC `short` is CPU-only; --gres=gpu:* may error). Set GRES=gpu:1 if your partition has GPUs.
GRES="${GRES:-}"
# Walltime: set per-mode below if unset; override with TIME=HH:MM:SS or --time …
TIME="${TIME:-}"
CPUS="${CPUS:-8}"
MEM="${MEM:-64G}"
MODE="dry-run-plan"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run-plan) MODE="dry-run-plan"; shift ;;
    --quick) MODE="quick"; shift ;;
    --full-retrieval) MODE="full-retrieval"; shift ;;
    --full-all) MODE="full-all"; shift ;;
    --account) ACCOUNT="$2"; shift 2 ;;
    --partition) PARTITION="$2"; shift 2 ;;
    --clusters) CLUSTERS="$2"; shift 2 ;;
    --gres) GRES="$2"; shift 2 ;;
    --time) TIME="$2"; shift 2 ;;
    --cpus) CPUS="$2"; shift 2 ;;
    --mem) MEM="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 [--dry-run-plan|--quick|--full-retrieval|--full-all] [--account A] [--partition P] [--clusters htc] [--gres G] ..."
      exit 0
      ;;
    *) echo "Unknown: $1"; exit 1 ;;
  esac
done

mkdir -p logs

# Use explicit `export` + `--export=ALL` so values can contain commas (e.g. GROUPS=1,3)
# without breaking sbatch's comma-separated --export list.
export CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-/data/engs-glass/engs2950/conda-envs/rag-segp}"

case "$MODE" in
  dry-run-plan)
    # Plan only; no GPU time needed (still request 1 task CPU)
    # Use SWEEP_GROUPS not GROUPS — GROUPS is a readonly bash variable (user gids).
    export SWEEP_GROUPS=all DRY_RUN=1 RETRIEVAL_ONLY=0
    GRES=""  # optional: no GPU for dry-run
    ;;
  quick)
    export SWEEP_GROUPS="1,3" SUBSET=5 N_EVAL_QUERIES=20 RETRIEVAL_ONLY=0 DRY_RUN=0
    ;;
  full-retrieval)
    export SWEEP_GROUPS=all RETRIEVAL_ONLY=1 DRY_RUN=0
    ;;
  full-all)
    export SWEEP_GROUPS=all RETRIEVAL_ONLY=0 DRY_RUN=0
    ;;
esac

# Sensible defaults: quick jobs ~2h; full grids need much more (use `long` + override TIME= if needed).
if [[ -z "$TIME" ]]; then
  case "$MODE" in
    dry-run-plan) TIME="00:30:00" ;;
    quick)        TIME="02:00:00" ;;
    full-retrieval) TIME="1-00:00:00" ;;   # 24h — all retrieval groups, full eval set
    full-all)       TIME="2-00:00:00" ;;   # 48h — includes LLM groups 2,8,10
  esac
fi

SBATCH_ARGS=(
  --job-name="rag-dispatch-${MODE}"
  --partition="$PARTITION"
  --account="$ACCOUNT"
  --time="$TIME"
  --cpus-per-task="$CPUS"
  --mem="$MEM"
  --output=logs/rag-dispatch_%j.out
  --error=logs/rag-dispatch_%j.err
  --export=ALL
)

if [[ -n "$GRES" ]]; then
  SBATCH_ARGS+=(--gres="$GRES")
fi
if [[ -n "$CLUSTERS" ]]; then
  SBATCH_ARGS+=(--clusters="$CLUSTERS")
fi

echo "sbatch ${SBATCH_ARGS[*]} eval/arc/run_sweep_dispatch.slurm"
sbatch "${SBATCH_ARGS[@]}" eval/arc/run_sweep_dispatch.slurm
