#!/usr/bin/env bash
# Run Groups 2, 8, 10 locally on RTX 3070 Ti with Ollama.
# Usage: ./eval/run_generation_sweeps_local.sh
#
# Estimated total time: 8-16 hours depending on model load times.
#   Group 8: 96 configs × 165 queries × ~3s/query ≈ 13 hours (largest)
#   Group 2: 162 configs but shares retrieval, ~3-6 hours
#   Group 10: 108 configs, ~4-8 hours
#
# Runs sequentially (Group 8 → 2 → 10). You can Ctrl-C and resume later;
# the CSV is append-only so completed configs won't be re-run... but the
# scripts don't skip existing config_ids, so you'd get duplicates.
# Better to let it finish or restart from scratch.

set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="./venv/bin/python"
LOG="eval/sweep_results/local_run_$(date +%Y%m%d_%H%M%S).log"

echo "=== Generation Sweep: Local RTX 3070 Ti ==="
echo "Start: $(date)"
echo "Log: $LOG"
echo ""

# Group 8 first (generation-only, no retrieval overhead per config)
echo "[1/3] Group 8: LLM Generation (96 configs × 165 queries)"
echo "  Models: llama3.2:3b, llama3.1:8b, gemma2:9b, mistral:7b"
echo "  Start: $(date)"
$PYTHON eval/sweeps/sweep_group8_llm_generation.py 2>&1 | tee -a "$LOG"
echo "  Done: $(date)"
echo ""

# Group 2 (retrieval + generation)
echo "[2/3] Group 2: Info Volume (162 configs × 165 queries)"
echo "  Start: $(date)"
$PYTHON eval/sweeps/sweep_group2_info_volume.py 2>&1 | tee -a "$LOG"
echo "  Done: $(date)"
echo ""

# Group 10 (end-to-end)
echo "[3/3] Group 10: E2E Faithfulness (108 configs × 165 queries)"
echo "  Start: $(date)"
$PYTHON eval/sweeps/sweep_group10_e2e_faithfulness.py 2>&1 | tee -a "$LOG"
echo "  Done: $(date)"
echo ""

echo "=== ALL DONE ==="
echo "End: $(date)"
echo "Results:"
for g in 2 8 10; do
  f=$(ls eval/sweep_results/group${g}_*.csv 2>/dev/null | head -1)
  if [[ -n "$f" ]]; then
    rows=$(wc -l < "$f")
    echo "  $f: $rows lines"
  fi
done
echo ""
echo "Quick validation (faithfulness should be > 0):"
$PYTHON -c "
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
