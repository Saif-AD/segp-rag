#!/usr/bin/env bash
###############################################################################
# One-shot setup + run script for a fresh cloud GPU instance (RunPod, Lambda, etc.)
# SSH in and run:   bash eval/run_on_cloud_gpu.sh
#
# What it does:
#   1. Installs Ollama + pulls all 4 models
#   2. Sets up Python venv with dependencies
#   3. Runs generation sweeps (Groups 8, 2, 10)
#   4. Prints validation summary
#
# Prerequisites: NVIDIA GPU with drivers, git, Python 3.10+, curl
###############################################################################
set -euo pipefail

REPO_URL="https://github.com/Saif-AD/rag-segp-handbook.git"
REPO_DIR="$HOME/rag-segp-handbook"

echo "============================================"
echo "  RAG Generation Sweeps — Cloud GPU Setup"
echo "============================================"
echo "Start: $(date)"
echo ""

# ── 1. Clone repo ────────────────────────────────────────────────────────────
if [[ -d "$REPO_DIR" ]]; then
  echo "[1/4] Repo exists, pulling latest..."
  cd "$REPO_DIR" && git pull origin main
else
  echo "[1/4] Cloning repo..."
  git clone "$REPO_URL" "$REPO_DIR"
  cd "$REPO_DIR"
fi
echo ""

# ── 2. Install Ollama + pull models ──────────────────────────────────────────
echo "[2/4] Installing Ollama..."
if ! command -v ollama &>/dev/null; then
  curl -fsSL https://ollama.com/install.sh | sh
fi

echo "Starting Ollama server..."
ollama serve &>/dev/null &
sleep 3

MODELS=("llama3.2:3b" "llama3.1:8b" "gemma2:9b" "mistral:7b")
for m in "${MODELS[@]}"; do
  echo "  Pulling $m ..."
  ollama pull "$m"
done

echo "Verifying Ollama..."
REPLY=$(echo "Reply OK" | ollama run llama3.2:3b 2>&1 | head -1)
echo "  Test response: $REPLY"
echo ""

# ── 3. Set up Python environment ─────────────────────────────────────────────
echo "[3/4] Setting up Python environment..."
cd "$REPO_DIR"

if [[ ! -d venv ]]; then
  python3 -m venv venv
fi
source venv/bin/activate

pip install --upgrade pip -q
pip install -q \
  sentence-transformers \
  faiss-cpu \
  torch \
  numpy

echo "  Python: $(python --version)"
echo "  Testing imports..."
python -c "import faiss; from sentence_transformers import SentenceTransformer; print('  OK')"
echo ""

# ── 4. Back up old broken CSVs and run sweeps ────────────────────────────────
echo "[4/4] Running generation sweeps..."
cd "$REPO_DIR"

mkdir -p eval/sweep_results/archive_ollama_not_found
for f in eval/sweep_results/group{2,8,10}_*.csv; do
  [[ -f "$f" ]] && mv "$f" eval/sweep_results/archive_ollama_not_found/ && echo "  Archived: $(basename $f)"
done

echo ""
echo "--- Group 8: LLM Generation (96 configs × 165 queries) ---"
echo "    Models: llama3.2:3b, llama3.1:8b, gemma2:9b, mistral:7b"
echo "    Start: $(date)"
python eval/sweeps/sweep_group8_llm_generation.py 2>&1 | tail -5
echo "    Done: $(date)"
echo ""

echo "--- Group 2: Info Volume (162 configs × 165 queries) ---"
echo "    Start: $(date)"
python eval/sweeps/sweep_group2_info_volume.py 2>&1 | tail -5
echo "    Done: $(date)"
echo ""

echo "--- Group 10: E2E Faithfulness (108 configs × 165 queries) ---"
echo "    Start: $(date)"
python eval/sweeps/sweep_group10_e2e_faithfulness.py 2>&1 | tail -5
echo "    Done: $(date)"
echo ""

# ── Validate ─────────────────────────────────────────────────────────────────
echo "============================================"
echo "  VALIDATION"
echo "============================================"
python -c "
import csv
from pathlib import Path
base = Path('eval/sweep_results')
all_ok = True
for g, name in [(8,'llm_generation'),(2,'info_volume'),(10,'e2e_faithfulness')]:
    fn = base / f'group{g}_{name}.csv'
    if not fn.exists():
        print(f'  Group {g}: MISSING'); all_ok = False; continue
    rows = []
    with open(fn, newline='') as f:
        for r in csv.DictReader(f):
            if r.get('group_id') == 'group_id': continue
            rows.append(r)
    faith = [float(r.get('faithfulness',0) or 0) for r in rows]
    nonzero = sum(1 for v in faith if v > 0)
    status = 'OK' if nonzero > 0 else 'FAILED (all zero)'
    print(f'  Group {g}: {len(rows)} rows, faithfulness>0: {nonzero}/{len(rows)} — {status}')
    if nonzero == 0: all_ok = False
if all_ok:
    print('\n  ALL GROUPS PASSED — data is ready')
else:
    print('\n  WARNING: some groups still have issues')
"

echo ""
echo "============================================"
echo "  DONE — $(date)"
echo "============================================"
echo ""
echo "To get results off this machine:"
echo "  scp -r $(whoami)@\$(hostname):$REPO_DIR/eval/sweep_results/ ./sweep_results_cloud/"
echo ""
echo "Or push to GitHub:"
echo "  cd $REPO_DIR && git add eval/sweep_results/ && git commit -m 'Add generation sweep results' && git push"
