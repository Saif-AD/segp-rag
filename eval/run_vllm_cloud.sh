#!/usr/bin/env bash
###############################################################################
# Fast vLLM-based sweep runner for cloud GPU pods (RunPod, Lambda, etc.)
#
# Usage:
#   bash eval/run_vllm_cloud.sh --group 8               # run Group 8 only
#   bash eval/run_vllm_cloud.sh --group 2                # run Group 2 only
#   bash eval/run_vllm_cloud.sh --group 10               # run Group 10 only
#   bash eval/run_vllm_cloud.sh --group all              # run all three
#
# vLLM serves one model at a time with continuous batching, which is
# 2-5x faster than Ollama for sequential inference.
#
# Prerequisites: NVIDIA GPU with drivers, git, Python 3.10+, curl
###############################################################################
set -euo pipefail

GROUP="${1:---group}"
GROUP="${2:-all}"

# Parse --group arg properly
while [[ $# -gt 0 ]]; do
  case $1 in
    --group) GROUP="$2"; shift 2 ;;
    *) shift ;;
  esac
done

REPO_URL="https://github.com/Saif-AD/rag-segp-handbook.git"
REPO_DIR="$HOME/rag-segp-handbook"
VLLM_PORT=8000
VLLM_URL="http://localhost:${VLLM_PORT}/v1"

HF_MODELS=(
  "meta-llama/Llama-3.2-3B-Instruct"
  "meta-llama/Llama-3.1-8B-Instruct"
  "google/gemma-2-9b-it"
  "mistralai/Mistral-7B-Instruct-v0.3"
)
OLLAMA_NAMES=(
  "llama3.2:3b"
  "llama3.1:8b"
  "gemma2:9b"
  "mistral:7b"
)

echo "============================================"
echo "  RAG Sweeps — vLLM Fast Mode"
echo "  Group: $GROUP"
echo "============================================"
echo "Start: $(date)"
echo ""

# ── 1. Clone/pull repo ───────────────────────────────────────────────────────
if [[ -d "$REPO_DIR" ]]; then
  echo "[1/3] Repo exists, pulling latest..."
  cd "$REPO_DIR" && git pull origin main 2>/dev/null || true
else
  echo "[1/3] Cloning repo..."
  git clone "$REPO_URL" "$REPO_DIR"
  cd "$REPO_DIR"
fi
echo ""

# ── 2. Python environment + vLLM ─────────────────────────────────────────────
echo "[2/3] Setting up Python + vLLM..."
cd "$REPO_DIR"

export TMPDIR=/workspace/tmp
mkdir -p "$TMPDIR"

if [[ ! -d /workspace/venv ]]; then
  python3 -m venv /workspace/venv
fi
source /workspace/venv/bin/activate

pip install --upgrade pip -q
pip install -q vllm sentence-transformers faiss-cpu numpy

echo "  Python: $(python --version)"
echo "  vLLM: $(python -c 'import vllm; print(vllm.__version__)' 2>/dev/null || echo 'checking...')"
echo ""

# ── Helper functions ──────────────────────────────────────────────────────────

start_vllm_server() {
  local hf_model="$1"
  echo "  Starting vLLM server for $hf_model ..."

  # Kill any existing vLLM server
  pkill -f "vllm.entrypoints" 2>/dev/null || true
  sleep 2

  python -m vllm.entrypoints.openai.api_server \
    --model "$hf_model" \
    --port $VLLM_PORT \
    --max-model-len 4096 \
    --dtype auto \
    --trust-remote-code \
    --gpu-memory-utilization 0.85 \
    &>/workspace/vllm_server.log &

  VLLM_PID=$!
  echo "  vLLM PID: $VLLM_PID"

  # Wait for server to be ready (up to 5 min)
  echo "  Waiting for server to be ready..."
  for i in $(seq 1 60); do
    if curl -s "$VLLM_URL/models" >/dev/null 2>&1; then
      echo "  Server ready! (${i}0s)"
      return 0
    fi
    sleep 10
  done
  echo "  ERROR: vLLM server failed to start. Check /workspace/vllm_server.log"
  cat /workspace/vllm_server.log | tail -n 20
  return 1
}

stop_vllm_server() {
  pkill -f "vllm.entrypoints" 2>/dev/null || true
  sleep 3
}

run_group_for_model() {
  local group_num="$1"
  local ollama_name="$2"
  local script=""

  case $group_num in
    8)  script="eval/sweeps/sweep_group8_llm_generation.py" ;;
    2)  script="eval/sweeps/sweep_group2_info_volume.py" ;;
    10) script="eval/sweeps/sweep_group10_e2e_faithfulness.py" ;;
  esac

  echo "    Running Group $group_num for model $ollama_name ..."
  python "$script" \
    --llm-backend vllm \
    --vllm-url "$VLLM_URL" \
    --llm-model-filter "$ollama_name"
}

run_group() {
  local group_num="$1"
  echo ""
  echo "=== Group $group_num — Start: $(date) ==="

  for i in "${!HF_MODELS[@]}"; do
    local hf_model="${HF_MODELS[$i]}"
    local ollama_name="${OLLAMA_NAMES[$i]}"

    echo ""
    echo "--- Model: $ollama_name ($hf_model) ---"
    start_vllm_server "$hf_model"
    run_group_for_model "$group_num" "$ollama_name"
    stop_vllm_server
  done

  echo "=== Group $group_num — Done: $(date) ==="
}

# ── 3. Run sweeps ────────────────────────────────────────────────────────────
echo "[3/3] Running sweeps with vLLM..."

# Archive old CSVs
mkdir -p eval/sweep_results/archive_old
for f in eval/sweep_results/group{2,8,10}_*.csv; do
  [[ -f "$f" ]] && mv "$f" eval/sweep_results/archive_old/ && echo "  Archived: $(basename "$f")"
done

case $GROUP in
  8)   run_group 8 ;;
  2)   run_group 2 ;;
  10)  run_group 10 ;;
  all)
    run_group 8
    run_group 2
    run_group 10
    ;;
  *)
    echo "Unknown group: $GROUP. Use 8, 2, 10, or all."
    exit 1
    ;;
esac

echo ""
echo "============================================"
echo "  DONE — $(date)"
echo "============================================"
echo ""
echo "Push results:"
echo "  cd $REPO_DIR && git add eval/sweep_results/ && git commit -m 'Add vLLM sweep results' && git push"
