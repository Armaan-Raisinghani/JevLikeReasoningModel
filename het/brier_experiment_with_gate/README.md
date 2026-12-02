# Brier-Penalty Gate Experiment:

This folder contains the key source notebooks, prepared task splits and accepted teacher traces, metrics, plots, training metadata, and a detailed analysis report for the Brier-penalty experiment. It is organized as a compact GitHub upload; large model weights and full prediction dumps are intentionally excluded.

## Experiment at a glance

The experiment studies whether adding a multiclass Brier penalty to a shared LoRA fine-tuning objective improves answer calibration and whether confidence-based or learned routing can trade inference time for accuracy. The model gives either a fast answer from the next-token distribution after `Answer:` or generates a reasoning trace before reading an answer distribution after `Final answer:`.

- **Base model:** Qwen/Qwen3-1.7B.
- **Training:** two epochs, seed 2026, learning rate 2e-4, LoRA rank 16, alpha 32, dropout 0.05, batch size 1, gradient accumulation 8, maximum sequence length 1,024.
- **Objective:** causal language-model loss on accepted teacher reasoning traces + answer-option cross entropy + `1.0 ×` multiclass Brier loss.
- **Tasks:** SST-2 sentiment, ANLI inference, ARC-Challenge science questions, MMLU general knowledge, and AQuA-RAT Word Math.
- **Data:** 500 train / 150 validation / 250 test records per task. Training uses 2,000 examples from the first four tasks and 345 accepted traces. Word Math training data is held out; Word Math is evaluated only.
- **Calibration:** fast and reasoning temperatures are fit on validation data from the four seen tasks.

The precise loss, preprocessing, and evaluation code are in `notebooks/brier_experiment_executed.ipynb`; `notebooks/current_jev.ipynb` contains the original experiment workflow. The longer technical discussion is in `docs/complete_analysis_report.md`.

## Main Brier test results

Metrics below use calibrated predictions over 1,250 test examples. Brier score is the mean sum of squared errors between each option probability vector and its one-hot label; lower is better.

| Task | Fast accuracy | Reasoning accuracy | Fast Brier | Reasoning Brier |
|---|---:|---:|---:|---:|
| Sentiment | 0.940 | 0.940 | 0.0965 | 0.1142 |
| Inference | 0.548 | 0.664 | 0.5881 | 0.5127 |
| Science questions | 0.832 | 0.868 | 0.2500 | 0.2553 |
| General knowledge | 0.560 | 0.608 | 0.5542 | 0.5587 |
| Word Math (held out) | 0.272 | 0.632 | 0.8089 | 0.4906 |
| **Overall** | **0.6304** | **0.7424** | **0.4595** | **0.3863** |

### Routing and live latency

The confidence gate escalates when calibrated fast confidence is below a threshold. Its threshold was selected on seen-task validation data to achieve accuracy within one percentage point of reasoning-only while minimizing escalation. The learned gate is a logistic regression trained on seen-task validation features to predict when reasoning would correct a fast error.

| Policy | Accuracy | Escalation rate | Average latency | P95 latency |
|---|---:|---:|---:|---:|
| Fast only | 0.6295 | 0% | 0.0324 s | 0.0340 s |
| Confidence gate | 0.7306 | 37.21% | 2.7340 s | 7.4471 s |
| Learned gate | 0.6327 | 0.96% | 0.1032 s | 0.0349 s |
| Reasoning only | 0.7424 | 100% | 7.3406 s | 7.5152 s |

The confidence gate recovers much of reasoning-only accuracy at a lower average latency. At its validation-selected threshold, the learned gate escalates very rarely and performs close to fast-only.

The learned gate was supposed to spot fast answers that reasoning could fix. It learned from just 56 such examples in the four familiar tasks (only 56 rescue cases were identified from 600, unknown reason why it's so low), then was also used on Word Math, which it had never seen during training. On the test set it sent only 12 of 1,247 examples to reasoning, so it had few chances to improve on the fast model. The small training sample and the new task may help explain the weak result, but this experiment cannot tell us exactly why.

## How to interpret these results

- The offline gate sweeps and their `headline_escalation_rates` summaries evaluate many thresholds/rates on test predictions. Treat those curves as descriptive; do not use them as unbiased estimates for a chosen policy.
- The live latency thresholds are selected on seen-task validation data and then applied to the measured test examples. Three initial test examples are warm-ups and excluded, leaving 1,247 measured records.
- Word Math is held out of training and gate fitting. Its results are one task/split, not evidence of broad mathematical generalization.
- Results are descriptive: there are no repeated-seed confidence intervals or significance tests. Changes between original and Brier runs cannot be claimed as statistically significant or attributed solely to the Brier term.
- The main Brier run is two epochs. `environment/experiment_config.txt` contains a stale one-epoch note referring to a separate backup run; the main trainer state records epoch 2 and 588 steps.

## Contents

- `notebooks/` — original workflow notebook and fully executed Brier experiment notebook with saved outputs.
- `data/` and `traces/` — prepared splits and accepted teacher reasoning traces used for the Brier run.
- `metrics/original/` — original experiment metrics and gate sweeps.
- `metrics/brier/` — Brier-run metrics, comparison, sweeps, and live latency records/summaries.
- `plots/` — all 14 Brier gate and accuracy-latency plots.
- `training/` — adapter configuration and final trainer state; **adapter weights are not included**.
- `environment/` — recorded package and runtime information.
- `docs/complete_analysis_report.md` — full 22-section technical analysis and consistency audit.

## Reproduction limits

This compact package does not contain base-model weights, LoRA adapter weights, or full prediction JSON files. The notebooks document the implementation, but reproducing inference/training requires access to the specified model and an appropriately configured environment. Saved metrics and plots are included for analysis without rerunning the pipeline.

