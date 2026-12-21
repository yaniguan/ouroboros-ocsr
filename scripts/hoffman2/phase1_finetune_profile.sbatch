#!/usr/bin/env bash
#SBATCH --job-name=ocsr-p1-ext
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# Phase 1 Extended SMILES GPU fine-tuning + profiling run (#163) for UCLA Hoffman2.
# Check available GPU partitions before submission: sinfo -o "%P %G"
# Override paths via environment variables:
#   REPO_DIR, DATA_DIR, RUN_DIR, CONFIG, CKPT_INIT, PMC_VAL_CSV, SUBSET100_CSV

set -euo pipefail

REPO_DIR="${REPO_DIR:-$(pwd)}"
DATA_DIR="${DATA_DIR:-$REPO_DIR/data}"
RUN_DIR="${RUN_DIR:-$REPO_DIR/runs/phase1_extended_${SLURM_JOB_ID:-local}}"
CONFIG="${CONFIG:-$REPO_DIR/configs/phase1_extended.yaml}"
PYTHON="${PYTHON:-python3}"

mkdir -p "$RUN_DIR/profile" "$RUN_DIR/train" "$RUN_DIR/eval" "$REPO_DIR/logs"

DMON_PID=""
cleanup() {
  if [[ -n "$DMON_PID" ]]; then
    kill "$DMON_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

cd "$REPO_DIR"
export OUROBOROS_NUM_WORKERS="${OUROBOROS_NUM_WORKERS:-$(( ${SLURM_CPUS_PER_TASK:-8} - 1 ))}"
export OMP_NUM_THREADS=1

# 1. Record environment and hardware provenance
{
  echo "date=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "host=$(hostname)"
  echo "git_head=$(git rev-parse HEAD)"
  echo "slurm_job_id=${SLURM_JOB_ID:-none}"
  "$PYTHON" -c "import torch, rdkit; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'avail', torch.cuda.is_available(), 'rdkit', rdkit.__version__)"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
} | tee "$RUN_DIR/env.txt"

# 2. Stage shards to node-local scratch when TMPDIR is available
STAGE_DIR="$DATA_DIR"
if [[ -n "${TMPDIR:-}" && -d "$DATA_DIR/extended_phase1/shards" ]]; then
  t0=$(date +%s)
  STAGE_DIR="$TMPDIR/ocsr_data"
  mkdir -p "$STAGE_DIR"
  rsync -a "$DATA_DIR/extended_phase1" "$STAGE_DIR/"
  if [[ -d "$DATA_DIR/real/pmc" ]]; then
    mkdir -p "$STAGE_DIR/real"
    rsync -a "$DATA_DIR/real/pmc" "$STAGE_DIR/real/"
  fi
  echo "stage_seconds=$(( $(date +%s) - t0 ))" | tee -a "$RUN_DIR/env.txt"
fi

# 3. Profile throughput, step-time breakdown, GPU memory/utilization, and torch profiler trace
"$PYTHON" scripts/profile_train.py \
  --config "$CONFIG" \
  --out-dir "$RUN_DIR/profile" \
  --name phase1_extended \
  --steps 50 \
  --warmup 10 \
  --trace-steps 5

# 4. Continuous GPU utilization & memory logging during full training
nvidia-smi dmon -s pucm -d 5 > "$RUN_DIR/gpu_dmon.csv" 2>&1 &
DMON_PID=$!

# 5. Full Phase 1 fine-tune (resumes from last.pt automatically on requeue)
"$PYTHON" -m ouroboros.train \
  --config "$CONFIG" \
  --out "$RUN_DIR/train"

# 6. Evaluate best checkpoint on plain PMC val and heldout attachment split
BEST_CKPT="$RUN_DIR/train/best.pt"
[[ -f "$BEST_CKPT" ]] || BEST_CKPT="$RUN_DIR/train/last.pt"

if [[ -d "$STAGE_DIR/real/pmc" ]]; then
  "$PYTHON" scripts/predict_real.py \
    --ckpt "$BEST_CKPT" \
    --shards "$STAGE_DIR/real/pmc" \
    --split val \
    --out "$RUN_DIR/eval/pmc_val_preds.csv"
  "$PYTHON" scripts/eval_predictions.py "$RUN_DIR/eval/pmc_val_preds.csv" \
    --markush \
    --json "$RUN_DIR/eval/pmc_val_report.json" \
    --md "$RUN_DIR/eval/pmc_val_report.md"
fi

if [[ -d "$STAGE_DIR/extended_phase1/shards" ]]; then
  "$PYTHON" scripts/predict_real.py \
    --ckpt "$BEST_CKPT" \
    --shards "$STAGE_DIR/extended_phase1/shards" \
    --split test \
    --out "$RUN_DIR/eval/heldout_attachment_preds.csv"
  "$PYTHON" scripts/eval_predictions.py "$RUN_DIR/eval/heldout_attachment_preds.csv" \
    --markush \
    --json "$RUN_DIR/eval/heldout_attachment_report.json" \
    --md "$RUN_DIR/eval/heldout_attachment_report.md"
fi

echo "Phase 1 extended fine-tuning and profiling complete: $RUN_DIR"
