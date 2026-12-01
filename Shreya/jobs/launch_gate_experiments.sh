#!/bin/bash
# =============================================================================
# launch_gate_experiments.sh
#
# Submits the gate comparison as a SLURM dependency chain:
#
#   [job_setup]  – builds splits + warms the fast/reasoning cache
#        |
#   ┌────┴────┬──────────┬──────────┬──────────┐
#   │         │          │          │          │
# [max_prob] [margin] [entropy] [combo]   [learned]   ← all run in parallel
#   │         │          │          │          │
#   └────┬────┴──────────┴──────────┴──────────┘
#        |
#   [job_collect]  – merges CSVs and prints final table
#
# Usage:
#   chmod +x launch_gate_experiments.sh
#   ./launch_gate_experiments.sh
# =============================================================================

set -euo pipefail

# =============================================================================
# CONFIG  –  derived directly from job 15006 / submit_hpc.slurm
# =============================================================================
ROOT="/scratch/${USER}/jev_escalation"
BASE_MODEL="Qwen/Qwen3-1.7B"
ADAPTER="checkpoints/lora_adapter"               # relative to ROOT; same as job 15006
SCRIPT_DIR="$(realpath "$(dirname "$(realpath "$0")")/../pipeline")"
PYTHON="/scratch/${USER}/myenv/bin/python"        # same python binary as job 15006
PARTITION="rtx"                                   # --partition=rtx in submit_hpc.slurm
GRES="gpu:1"                                      # --gres=gpu:1 in submit_hpc.slurm
CPUS=4                                            # --cpus-per-task=4 in submit_hpc.slurm
MEM="32G"                                         # --mem=32G in submit_hpc.slurm
TIME_SETUP="01:30:00"
TIME_GATE="01:00:00"
TIME_COLLECT="00:10:00"
# Hyperparams  (all match run_jev_hpc_pipeline.py defaults used in job 15006)
SEED=2026
TRAIN_PER_TASK=500
TEST_FRACTION=0.20
ACCURACY_GAP=0.03
MAX_REASON_TOKENS=256
WARMUP=3
# =============================================================================

echo "============================================================"
echo " JEV Gate Comparison – SLURM launcher"
echo " Root      : $ROOT"
echo " Model     : $BASE_MODEL"
echo " Adapter   : $ADAPTER"
echo " Python    : $PYTHON"
echo " Partition : $PARTITION"
echo "============================================================"
echo ""

mkdir -p "${ROOT}/logs"

common_opts=(
    --partition="${PARTITION}"
    --gres="${GRES}"
    --cpus-per-task="${CPUS}"
    --mem="${MEM}"
    --output="${ROOT}/logs/%x_%j.out"
    --error="${ROOT}/logs/%x_%j.err"
)

# Helper: submit and return numeric job id
submit() { sbatch --parsable "$@"; }

# =============================================================================
# JOB 1 – setup
#   Runs gate_comparison.py with --gates max_prob to:
#     1. Build splits_gate.json (500 train/task, 80/20 val/test)
#     2. Populate val_fast, val_reason, test_fast, test_reason_tails caches
#   All gate jobs depend on this finishing (afterok).
# =============================================================================
SETUP_SCRIPT=$(mktemp /tmp/jev_setup_XXXXXX.sh)
cat > "${SETUP_SCRIPT}" << EOF
#!/bin/bash
#SBATCH --job-name=jev_setup
#SBATCH --time=${TIME_SETUP}

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export HF_HOME="/scratch/\${USER}/.cache/huggingface"
export HF_DATASETS_CACHE="${ROOT}/cache/datasets"
export TRANSFORMERS_CACHE="${ROOT}/cache/hub"
export TMPDIR="${ROOT}/tmp"
mkdir -p "\${TMPDIR}" "\${HF_HOME}"

echo "[setup] Building splits and warming inference cache..."
${PYTHON} "${SCRIPT_DIR}/gate_comparison.py" \\
    --root               "${ROOT}" \\
    --adapter            "${ADAPTER}" \\
    --base-model         "${BASE_MODEL}" \\
    --seed               ${SEED} \\
    --train-per-task     ${TRAIN_PER_TASK} \\
    --test-fraction      ${TEST_FRACTION} \\
    --target-accuracy-gap ${ACCURACY_GAP} \\
    --max-reason-tokens  ${MAX_REASON_TOKENS} \\
    --warmup             ${WARMUP} \\
    --gates max_prob

echo "[setup] Done."
EOF

SETUP_JID=$(submit "${common_opts[@]}" "${SETUP_SCRIPT}")
echo "  Submitted setup job        : ${SETUP_JID}"

# =============================================================================
# JOBS 2–6 – one per gate, all afterok:setup, running in parallel
# =============================================================================
declare -A GATE_JIDS

for GATE in max_prob margin entropy combo learned; do

    GATE_SCRIPT=$(mktemp /tmp/jev_gate_${GATE}_XXXXXX.sh)
    cat > "${GATE_SCRIPT}" << EOF
#!/bin/bash
#SBATCH --job-name=jev_gate_${GATE}
#SBATCH --time=${TIME_GATE}

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export HF_HOME="/scratch/\${USER}/.cache/huggingface"
export HF_DATASETS_CACHE="${ROOT}/cache/datasets"
export TRANSFORMERS_CACHE="${ROOT}/cache/hub"
export TMPDIR="${ROOT}/tmp"
mkdir -p "\${TMPDIR}" "\${HF_HOME}"

echo "[gate:${GATE}] Starting..."
${PYTHON} "${SCRIPT_DIR}/gate_comparison.py" \\
    --root               "${ROOT}" \\
    --adapter            "${ADAPTER}" \\
    --base-model         "${BASE_MODEL}" \\
    --seed               ${SEED} \\
    --train-per-task     ${TRAIN_PER_TASK} \\
    --test-fraction      ${TEST_FRACTION} \\
    --target-accuracy-gap ${ACCURACY_GAP} \\
    --max-reason-tokens  ${MAX_REASON_TOKENS} \\
    --warmup             ${WARMUP} \\
    --gates              ${GATE} \\
    --output             "${ROOT}/metrics/gate_${GATE}"

echo "[gate:${GATE}] Done. Results in ${ROOT}/metrics/gate_${GATE}/"
EOF

    JID=$(submit "${common_opts[@]}" \
          --dependency="afterok:${SETUP_JID}" \
          "${GATE_SCRIPT}")
    GATE_JIDS[$GATE]=$JID
    echo "  Submitted gate:${GATE} job  : ${JID}  (depends on ${SETUP_JID})"
done

# Build afterok dependency list for collect job
ALL_GATE_JIDS="${GATE_JIDS[max_prob]}:${GATE_JIDS[margin]}:${GATE_JIDS[entropy]}:${GATE_JIDS[combo]}:${GATE_JIDS[learned]}"

# =============================================================================
# JOB 7 – collect: no GPU needed, just CSV merging
# =============================================================================
COLLECT_SCRIPT=$(mktemp /tmp/jev_collect_XXXXXX.sh)
cat > "${COLLECT_SCRIPT}" << EOF
#!/bin/bash
#SBATCH --job-name=jev_collect
#SBATCH --time=${TIME_COLLECT}
#SBATCH --mem=4G
#SBATCH --cpus-per-task=2

echo "============================================================"
echo " JEV Gate Comparison – Final Results"
echo "============================================================"

OUT="${ROOT}/metrics/gate_comparison_all.csv"
HEADER_WRITTEN=0

for GATE in max_prob margin entropy combo learned; do
    CSV="${ROOT}/metrics/gate_\${GATE}/gate_comparison.csv"
    if [[ -f "\${CSV}" ]]; then
        if [[ \${HEADER_WRITTEN} -eq 0 ]]; then
            cat "\${CSV}" > "\${OUT}"
            HEADER_WRITTEN=1
        else
            tail -n +2 "\${CSV}" >> "\${OUT}"
        fi
    else
        echo "WARNING: missing results for gate \${GATE} (\${CSV})"
    fi
done

echo ""
echo "Merged CSV: \${OUT}"
echo ""

if command -v column &>/dev/null; then
    column -t -s, "\${OUT}"
else
    cat "\${OUT}"
fi

echo ""
echo "============================================================"
echo " Individual JSON files:"
for GATE in max_prob margin entropy combo learned; do
    echo "  \${GATE}: ${ROOT}/metrics/gate_\${GATE}/gate_comparison.json"
done
echo "============================================================"
EOF

COLLECT_JID=$(submit "${common_opts[@]}" \
    --gres="" \
    --mem="4G" \
    --cpus-per-task=2 \
    --dependency="afterok:${ALL_GATE_JIDS}" \
    "${COLLECT_SCRIPT}")

echo "  Submitted collect job      : ${COLLECT_JID}  (depends on all gate jobs)"
echo ""
echo "============================================================"
echo " Dependency chain:"
echo "   ${SETUP_JID} (setup)"
echo "     ├── ${GATE_JIDS[max_prob]} (max_prob)"
echo "     ├── ${GATE_JIDS[margin]}   (margin)"
echo "     ├── ${GATE_JIDS[entropy]}  (entropy)"
echo "     ├── ${GATE_JIDS[combo]}    (combo)"
echo "     └── ${GATE_JIDS[learned]}  (learned)"
echo "           └── ${COLLECT_JID} (collect)"
echo ""
echo " Monitor:  squeue -u \${USER}"
echo " Logs:     ${ROOT}/logs/"
echo " Results:  ${ROOT}/metrics/"
echo "============================================================"
