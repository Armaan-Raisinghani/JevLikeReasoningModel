#!/bin/bash
#SBATCH --job-name=jev_gates
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --time=04:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G

# ---------------------------------------------------------------------------
# JEV Gate Comparison  –  SLURM submission script
#
# Evaluates five gating strategies (max_prob, margin, entropy, combo, learned)
# against a shared frozen data split (500 train/task × 4 tasks, 20% test).
#
# Requires:  a trained LoRA adapter in $ROOT/checkpoints/lora_adapter
#            (or pass --adapter to gate_comparison.py directly)
#
# Edit ROOT and BASE_MODEL below, then:
#   sbatch submit_gate_comparison.slurm
# ---------------------------------------------------------------------------

ROOT="/scratch/${USER}/jev_escalation"
BASE_MODEL="Qwen/Qwen3-1.7B"
ADAPTER="checkpoints/lora_adapter"      # relative to ROOT
SCRIPT_DIR="$(realpath "$(dirname "$(realpath "$0")")/../pipeline")"

echo "============================================================"
echo " JEV Gate Comparison"
echo " Root       : $ROOT"
echo " Model      : $BASE_MODEL"
echo " Adapter    : $ADAPTER"
echo " Script dir : $SCRIPT_DIR"
echo " Node       : $(hostname)"
echo " GPU        : $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'none')"
echo "============================================================"

# ── Environment setup ───────────────────────────────────────────────────────
source ~/.bashrc
conda activate jev 2>/dev/null || true          # adjust to your env name

export HF_HOME="${ROOT}/cache"
export HF_DATASETS_CACHE="${ROOT}/cache/datasets"
export TRANSFORMERS_CACHE="${ROOT}/cache/hub"
export TMPDIR="${ROOT}/tmp"
mkdir -p "${TMPDIR}"

# ── Run gate comparison ─────────────────────────────────────────────────────
python "${SCRIPT_DIR}/gate_comparison.py" \
    --root         "${ROOT}" \
    --adapter      "${ADAPTER}" \
    --base-model   "${BASE_MODEL}" \
    --train-per-task 500 \
    --test-fraction  0.20 \
    --target-accuracy-gap 0.03 \
    --warmup 3 \
    --seed 2026 \
    --gates max_prob margin entropy combo learned

EXIT_CODE=$?

echo ""
echo "============================================================"
echo " Finished with exit code: ${EXIT_CODE}"
echo " Outputs:"
ls -lh "${ROOT}/metrics/gate_comparison."* 2>/dev/null
echo "============================================================"

exit ${EXIT_CODE}
