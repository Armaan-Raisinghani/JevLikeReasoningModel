# JEV Gate Comparison Experiments (`unmerged_lora` vs `merged_lora`)

Local archive of all inference outputs, SLURM logs, and evaluation results moved from `/scratch/shreya.khanna.ug24/jev_escalation/` (with `splits_gate.json` also kept in `/scratch/shreya.khanna.ug24/jev_escalation/data/`).

## Directory Structure

```text
gate_comparison/
├── README.md
├── shared/
│   └── splits_gate.json               # Dataset splits (500 train/task, 4 tasks, val=2170, test=540)
├── runs/unmerged_lora/                     # Run 1 (Nov 30, 2026): LoRA adapter attached unmerged
│   ├── results/
│   │   ├── gate_comparison_all.csv    # Merged 5-gate summary table
│   │   ├── gate_comparison.csv        # Setup job summary (max_prob)
│   │   ├── gate_comparison.json       # Setup job JSON (includes fast_only & always_reason baselines)
│   │   ├── gate_max_prob/
│   │   ├── gate_margin/
│   │   ├── gate_entropy/
│   │   ├── gate_combo/
│   │   └── gate_learned/
│   ├── outputs/                       # Cached model predictions/logits/tails
│   │   ├── val_fast.json
│   │   ├── val_reason.json
│   │   ├── test_fast.json
│   │   └── test_reason_tails.json
│   └── logs/                          # SLURM logs: 18509–18515 (+ 18417 partial val_fast setup)
└── runs/merged_lora/                       # Run 2 (Dec 1, 2026): LoRA adapter merged via merge_and_unload()
    ├── results/
    │   ├── gate_comparison_all.csv    # Merged 5-gate summary table
    │   ├── gate_comparison.csv        # Setup job summary (max_prob)
    │   ├── gate_comparison.json       # Setup job JSON (includes fast_only & always_reason baselines)
    │   ├── gate_max_prob/
    │   ├── gate_margin/
    │   ├── gate_entropy/
    │   ├── gate_combo/
    │   └── gate_learned/
    ├── outputs/                       # Cached model predictions/logits/tails
    │   ├── val_fast.json
    │   ├── val_reason.json
    │   ├── test_fast.json
    │   └── test_reason_tails.json
    └── logs/                          # SLURM logs: 18966–18972
```

## Configuration

- **Base model:** `Qwen/Qwen3-1.7B` (`torch.bfloat16`)
- **Adapter:** `/scratch/shreya.khanna.ug24/jev_escalation/checkpoints/lora_adapter`
- **Splits:** `gate_comparison/shared/splits_gate.json` (`seed=2026`, `train_per_task=500`, `test_fraction=0.20`, `target_accuracy_gap=0.03`, `max_reason_tokens=256`, `warmup=3`)
- **Hardware:** `NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb`

## Results Summary

### 1. Unmerged LoRA (`unmerged_lora`)

Baselines (`test`, `n=537` evaluated): `fast_only` acc = `0.6927`, lat = `0.030s` | `always_reason` acc = `0.7318`, lat = `6.755s`

| gate | accuracy | accuracy_vs_fast | accuracy_vs_reason | avg_latency_s | speedup_vs_reason | escalation_rate | avg_tokens | val_esc_rate | ece | nll | brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| max_prob | 0.7207 | +0.0279 | -0.0112 | 0.8328 | 8.11x | 0.1192 | 30.5 | 0.1143 | 0.2428 | 1.4853 | 0.5085 |
| margin | 0.7169 | +0.0242 | -0.0149 | 0.8082 | 8.36x | 0.1155 | 29.6 | 0.1147 | 0.2455 | 1.4889 | 0.5123 |
| entropy | 0.7207 | +0.0279 | -0.0112 | 0.7329 | 9.22x | 0.1043 | 26.7 | 0.1023 | 0.2374 | 1.4312 | 0.5035 |
| combo | 0.7225 | +0.0298 | -0.0093 | 0.7579 | 8.91x | 0.1080 | 27.6 | 0.1069 | 0.2372 | 1.4477 | 0.5040 |
| learned | 0.7188 | +0.0261 | -0.0130 | 0.6582 | 10.26x | 0.0931 | 23.8 | 0.0926 | 0.2238 | 1.3108 | 0.4884 |

### 2. Merged LoRA (`merged_lora`)

Baselines (`test`, `n=537` evaluated): `fast_only` acc = `0.6890`, lat = `0.018s` | `always_reason` acc = `0.7188`, lat = `3.831s`

| gate | accuracy | accuracy_vs_fast | accuracy_vs_reason | avg_latency_s | speedup_vs_reason | escalation_rate | avg_tokens | val_esc_rate | ece | nll | brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| max_prob | 0.7039 | +0.0149 | -0.0149 | 0.4148 | 9.24x | 0.1043 | 26.7 | 0.0977 | 0.2562 | 1.6093 | 0.5321 |
| margin | 0.7076 | +0.0186 | -0.0112 | 0.4222 | 9.07x | 0.1061 | 27.2 | 0.0977 | 0.2529 | 1.6051 | 0.5284 |
| entropy | 0.7114 | +0.0223 | -0.0074 | 0.3864 | 9.91x | 0.0968 | 24.8 | 0.0940 | 0.2429 | 1.5084 | 0.5149 |
| combo | 0.7169 | +0.0279 | -0.0019 | 0.3579 | 10.71x | 0.0894 | 22.9 | 0.0894 | 0.2356 | 1.4374 | 0.5041 |
| learned | 0.7132 | +0.0242 | -0.0056 | 0.3798 | 10.09x | 0.0950 | 24.3 | 0.0908 | 0.2327 | 1.3207 | 0.4923 |
