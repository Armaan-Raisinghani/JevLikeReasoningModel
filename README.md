# Selective Reasoning with a Jev-Like Qwen Model

AI3001 - Deep Learning course project

Can a language model answer easy questions quickly and spend extra computation only when reasoning is likely to help? This project studies that question with a Qwen3 model adapted for restricted multiple-choice prediction. The system first produces a fast probability distribution over the supplied answer choices. A gate then decides whether to return that answer or escalate the question to a second pass that generates a short reasoning trace before answering.

The project combines LoRA adaptation, confidence and entropy-based routing, learned rescue gates, calibration, held-out-task evaluation, Brier-loss ablations, and model-efficiency experiments.

## Final result

The final deck reports the strongest measured operating point from the merged-LoRA gate comparison:

| Policy | Accuracy | Questions escalated | Mean latency |
|---|---:|---:|---:|
| Fast only | 68.90% | 0% | 0.018 s |
| Entropy gate | 71.14% | 9.68% | 0.386 s |
| **Combo gate** | **71.69%** | **8.94%** | **0.358 s** |
| Always reason | 71.88% | 100% | 3.831 s |

The combo gate was therefore 0.19 percentage points below the always-reason baseline while using about 10.7x less mean latency. It combines fast-answer confidence with entropy of the full answer distribution. These numbers are from 537 scored test questions and reconstructed measured paths; they are an experimental result, not a deployment guarantee.

The underlying table is [`Shreya/gate_comparison/runs/merged_lora/results/gate_comparison_all.csv`](Shreya/gate_comparison/runs/merged_lora/results/gate_comparison_all.csv), and the full per-policy baselines are in [`gate_comparison.json`](Shreya/gate_comparison/runs/merged_lora/results/gate_comparison.json).

## Research question and hypothesis

Always answering immediately is fast but can fail on questions that benefit from additional computation. Always generating a reasoning trace may improve difficult-question accuracy, but it imposes unnecessary token and latency costs on easy questions.

Our hypothesis was that a single adapted model can use its fast-pass output to allocate reasoning selectively: keep high-confidence answers fast and route uncertain or potentially rescuable answers to the reasoning path.

## Method

1. Multiple-choice examples are converted into a common format with a question, candidate options, and a correct option index.
2. The base model reads the prompt and produces probabilities only for the valid option letters. This is the fast path.
3. The reasoning path generates up to 256 tokens and then produces another restricted distribution over the option letters.
4. A shared LoRA adapter is trained on direct-answer examples and accepted reasoning traces. The trace teacher is Qwen3-4B.
5. Validation data is used for temperature calibration and gate-threshold selection. The test set is used for final evaluation.
6. A gate either returns the fast answer or replaces it with the reasoning answer. We compare fast-only, always-reason, scalar confidence gates, entropy gates, a confidence/entropy combo gate, and a learned logistic-regression gate.

The fast and reasoning outputs are not free-form answer generation: probabilities are restricted to the option letters supplied by each question. This makes the two modes directly comparable and permits accuracy, calibration, escalation, token, and latency measurements.

## Tasks and data

The common experiment uses five task families:

| Task | Dataset | Options | Role |
|---|---|---:|---|
| Sentiment | SST-2 | 2 | Seen during adaptation |
| Inference | ANLI round 1 | 3 | Seen during adaptation |
| Science | ARC-Challenge | 4 | Seen during adaptation |
| General knowledge | MMLU, all | 4 | Seen during adaptation |
| Word math | AQuA-RAT | 5 | Held out from adaptation |

The original controlled setup samples 500 training, 150 validation, and 250 test examples per task. Word math is held out from model adaptation and is used to test transfer to an unseen task. Some later gate-comparison runs use a different 537-question test cache; results from different runs should not be combined into one leaderboard.

Option order is shuffled with a fixed seed, example IDs are checked for overlap, and questions with more than five options are excluded. Dataset versions and cached samples are not guaranteed to be available in this checkout.

## Model and training configuration

- Base model: `Qwen/Qwen3-1.7B`
- Reasoning-trace teacher: `Qwen/Qwen3-4B`
- Fallback model in the original notebook: `Qwen/Qwen3-0.6B`
- LoRA rank / alpha / dropout: `16 / 32 / 0.05`
- Learning rate: `2e-4`
- Training: 2 epochs, batch size 1, gradient accumulation 8
- Maximum sequence length: 1,024 tokens
- Maximum reasoning generation: 256 tokens
- Seed: `2026`
- Main loss: restricted answer cross-entropy plus causal language-model loss on accepted reasoning traces

The final gate comparison also evaluates merged versus unmerged LoRA. Merging folds the adapter update into the base weights before inference, reducing the per-forward adapter overhead without changing the learned adapter itself.

## Repository map

```text
.
|-- README.md                         # This project guide
|-- PROJECT_OVERVIEW.md               # Early project motivation and hypotheses
|-- Gitanjali/JevLikeReasoningModel/  # Executed baseline notebook and metrics
|-- Shreya/                           # Main HPC pipeline and final gate comparison
|   |-- pipeline/                     # Training/inference and gate implementations
|   |-- gate_comparison/              # Merged/unmerged results, outputs, and logs
|   |-- baseline/                     # Confidence-gated baseline tables
|   `-- jobs/                         # SLURM launchers
|-- gracy/                            # Leave-One-Task-Out gate generalisation
|-- het/                              # Brier-penalty calibration ablation
`-- Armaan_R/                         # LoRA, smaller-model, pruning, and efficiency studies
```

### Main entry points

- [`Shreya/pipeline/run_jev_hpc_pipeline.py`](Shreya/pipeline/run_jev_hpc_pipeline.py) prepares data, trains the LoRA adapter, calibrates predictions, and evaluates routing.
- [`Shreya/pipeline/gate_comparison.py`](Shreya/pipeline/gate_comparison.py) evaluates `max_prob`, `margin`, `entropy`, `combo`, and `learned` gates against shared cached predictions.
- [`Shreya/jobs/launch_gate_experiments.sh`](Shreya/jobs/launch_gate_experiments.sh) submits the setup, parallel gate jobs, and collection job on SLURM.
- [`gracy/scripts/run_loto_experiment.py`](gracy/scripts/run_loto_experiment.py) evaluates whether a learned gate transfers when one task is excluded from gate training.
- [`het/brier_experiments/brier_experiment.ipynb`](het/brier_experiments/brier_experiment.ipynb) tests adding a Brier penalty to the training objective.
- [`Armaan_R/train_jev_efficiency_experiments.py`](Armaan_R/train_jev_efficiency_experiments.py) compares frozen models, LoRA placement, top-layer tuning, and pruning.

## Other findings

### Calibration ablation

The Brier-loss experiment improved fast-mode calibration on its matched 1,250-example comparison: fast ECE changed from 0.0830 to 0.0449, fast NLL from 0.8938 to 0.8613, and fast accuracy from 62.80% to 63.36%. Reasoning accuracy changed from 74.00% to 73.28%. Since the main objective was accuracy and routing performance did not show a clear improvement, the final experiments retained the original loss. See [`het/brier_experiments/brier_outputs/metrics/comparison_original_vs_brier.csv`](het/brier_experiments/brier_outputs/metrics/comparison_original_vs_brier.csv).

### Learned-gate generalisation

The `gracy` track uses strict validation partitions, Leave-One-Task-Out configurations, matched escalation rates, and five robustness seeds. Its results show that learned rescue gates can work on seen tasks, but transfer to unseen task formats, especially word math, is variable. See [`gracy/README.md`](gracy/README.md), [`loto_generalisation_summary.csv`](gracy/results/loto_generalisation_summary.csv), and [`robustness_multiseed.csv`](gracy/results/robustness_multiseed.csv).

### Model-efficiency variants

The exploratory smoke comparisons found that all-projection LoRA reached 64% learned-gate accuracy on a 100-question smoke test, while the frozen 1.7B reference reached 63%. A 25% block-pruned model reached 30% and did not show a reliable latency advantage. These small smoke runs are useful diagnostics, not replacements for the final gate comparison. See [`Armaan_R/efficiency_variant_comparison.md`](Armaan_R/efficiency_variant_comparison.md).

## Reproduction

The repository is an experiment record, not a packaged application. The recorded workflows were run on Linux GPU/SLURM environments and use scratch paths, Hugging Face downloads, and substantial storage. Windows users should use an appropriate Linux/cluster environment rather than running the SLURM scripts directly in PowerShell.

### Environment

The closest recorded dependency specification is [`Gitanjali/JevLikeReasoningModel/requirements.txt`](Gitanjali/JevLikeReasoningModel/requirements.txt). It records PyTorch `2.11.0+cu128` and scikit-learn `1.9.1`; the remaining packages are intentionally less tightly pinned because the original notebook did not capture every package version.

At minimum, the workflows require Python, CUDA-compatible PyTorch, Jupyter, NumPy, pandas, SciPy, Matplotlib, scikit-learn, Hugging Face `datasets`/`transformers`/`peft`/`accelerate`, and access to the Qwen models and datasets.

### Run the original notebook

Open [`current_jev_executed.ipynb`](Gitanjali/JevLikeReasoningModel/notebooks/current_jev_executed.ipynb), set its `ROOT` output directory to a writable location, review the model/cache settings, and execute cells from top to bottom. A smoke run can be enabled through the notebook’s `SMOKE_TEST` setting, but its results are not comparable with the saved full runs.

### Run the gate comparison on SLURM

Place a trained adapter at the path expected by the launcher, edit the cluster-specific paths in [`submit_gate_comparison.slurm`](Shreya/jobs/submit_gate_comparison.slurm) or [`launch_gate_experiments.sh`](Shreya/jobs/launch_gate_experiments.sh), then submit:

```bash
cd JevLikeReasoningModel
sbatch Shreya/jobs/submit_gate_comparison.slurm
```

For the dependency-chain launcher:

```bash
cd JevLikeReasoningModel/Shreya/jobs
chmod +x launch_gate_experiments.sh
./launch_gate_experiments.sh
```

The scripts assume a trained LoRA adapter, one CUDA GPU, SLURM, and writable scratch storage. They create cached splits and predictions before evaluating the gates. Existing saved result tables can be inspected without reproducing the GPU run.

## What is and is not included

Included are source scripts, notebooks, configurations, selected prediction summaries, result tables, plots, and experiment notes. The checkout does not include the large model weights, LoRA checkpoints, Hugging Face caches, teacher traces in every track, or all raw prediction archives. Consequently, reproducing every number from a clean machine requires downloading the models/datasets and rerunning the relevant training and inference stages.

Timing values are hardware- and implementation-dependent. Some reports reconstruct a routed latency from separately measured fast and reasoning paths; they should not be interpreted as a universal end-to-end serving benchmark.

## Limitations

- The evaluation samples are modest and several exploratory comparisons use only 100 questions.
- Results come from particular model, prompt, dataset, hardware, and cache configurations.
- Word math is a held-out task, but transfer to genuinely new formats remains unreliable.
- A gate selected by inspecting a test sweep can overstate generalisation; validation-only threshold selection is needed for a deployment claim.
- Accuracy, calibration, and latency are reported together because no single metric captures the quality/cost trade-off.

## Team

Armaan R · Gitanjali A · Gracy T · Het P · Shreya K

AI3001 - Deep Learning
