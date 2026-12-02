# Complete Analysis of the Brier Experiment Package

**Analysis scope.** This report is based on the files present in the workspace at the time of inspection. No training, evaluation, package installation, or project-file edits were performed. The only workspace write in this task is this report.

## 1. Executive Summary

The package contains an original multi-task experiment, a Brier-penalty rerun, a one-epoch Brier backup, saved predictions and metrics, LoRA checkpoints, notebooks, and SLURM logs. The main Brier run is the two-epoch run under `brier_outputs/`; its trainer state reaches epoch 2.0 and global step 588. `source/brier_experiment_executed.ipynb` has saved outputs through the evaluation and live latency sections and no saved notebook error outputs. The final SLURM log, `slurm_brier_18363.out`, says the run completed successfully.

The experiment uses Qwen3-1.7B, fine-tuned with a shared LoRA adapter on 2,000 examples from four tasks plus 345 accepted teacher reasoning traces. Word Math has 500 training examples in the saved split but is excluded from all training stages; it is evaluated as held out. Every task has 150 validation and 250 test examples. The model is evaluated in a short “fast” mode and a generated reasoning mode.

On the Brier test run (1,250 examples), fast accuracy is 0.6304, versus 0.7424 for reasoning-only. The corresponding multiclass Brier scores are 0.4595 and 0.3863. Reasoning improves accuracy substantially on inference and held-out Word Math, while it slightly worsens accuracy on general knowledge; calibration metrics also vary by task. A validation-selected confidence gate in the live benchmark reaches 0.7306 accuracy at a 37.21% escalation rate, with 2.734 seconds average and 7.447 seconds P95. The learned gate selected on validation escalates only 0.96% and reaches 0.6327 accuracy, close to fast-only rather than reasoning-only. These are descriptive results, not significance-tested results.

The key methodological caution is that the offline gate sweeps and the `headline_escalation_rates_brier.json` values use the test predictions to construct/assess test curves and required-rate summaries. They are exploratory test-set descriptions and should not be treated as validation-selected policy performance. The separately reported live thresholds (confidence 0.37, learned 0.99) are selected on seen-task validation data and then applied to test data. A further configuration discrepancy exists: the root `environment/experiment_config.txt` says the Brier run trained one epoch, while the executed notebook, metadata, two-epoch checkpoint and two-epoch SLURM job indicate two epochs. The one-epoch backup artifacts explain the stale note.

The saved Brier metrics were independently checked against calibrated predictions and agree. The original metrics were also independently reproduced by applying the saved original temperatures to `predictions/stage5_test.json`. No statistical tests or confidence intervals are present. The live latency arrays contain 1,247 records each, consistent with excluding the first three of 1,250 test examples.

## 2. Research Objective and Motivation

The implemented question is whether adding a Brier-score penalty to a shared LoRA fine-tuning objective changes answer quality and probability calibration, and whether confidence-based or learned routing can reserve a slower reasoning generation pass for examples likely to benefit from it. The motivating trade-off visible in the code is between answering from the next-token distribution after `Answer:` and spending additional inference time generating a reasoning trace before reading the final answer distribution.

The Brier penalty is an auxiliary training loss on a restricted answer-option distribution. It penalizes squared distance between that distribution and the one-hot correct option. Cross entropy on the same answer readout is also included, as is causal language-modeling loss on accepted teacher traces. The code therefore studies a *combined* objective rather than a Brier-only objective.

The stated experimental purpose is to compare fast and reasoning accuracy/calibration, measure selective escalation trade-offs, and record live latency. The files do not establish a causal attribution of any observed difference to the Brier term alone: no repeated seeds, ablation isolating the penalty under otherwise matched training, uncertainty estimates, or significance tests are present. The original-versus-Brier comparison is useful descriptive evidence but should not be read as a controlled statistical conclusion.

## 3. Experiment Architecture and Workflow

The package’s workflow, reconstructed from `source/current_jev.ipynb`, `source/brier_experiment_executed.ipynb`, the saved artifacts, and `run_brier_latency.sbatch`, is:

1. Load five source datasets, map each to a common multiple-choice record, deterministically shuffle options and create hashed IDs; persist the resulting split in `data/splits.json`.
2. Use a teacher model to generate reasoning for selected training examples from the four seen tasks. Keep a trace only when its final answer matches the gold label; save accepted traces in `traces/train_traces.json`.
3. Train a shared Qwen3-1.7B LoRA adapter on seen-task direct-answer records and accepted reasoning traces. The Brier version adds answer cross entropy and a Brier term to the reasoning LM objective.
4. Generate fast and reasoning predictions on validation examples. Fit fast and reasoning temperatures on the four seen-task validation tasks. Fit the learned rescue gate on seen-task validation rows.
5. Generate and calibrate test predictions. Produce task metrics, threshold and learned-gate sweeps, per-task figures, and test-derived headline escalation rates.
6. For the live benchmark, select thresholds on seen-task validation, warm up on three examples, and time fast passes and any requested reasoning tails on the remaining test examples. Measure reasoning-only separately.

The root `metrics/` and `predictions/` directories hold the original experiment’s artifacts. `brier_outputs/` is the main Brier run. `brier_outputs_one_epoch_backup/` is a separate one-epoch run, not an alternate copy of the two-epoch metrics. The executed notebook says it reuses the existing splits and teacher traces rather than regenerating them.

## 4. Dataset and Experimental Design

### Tasks and source datasets

`source/current_jev.ipynb`, cells 5–6, identifies the source datasets and preprocessing. The package’s `data/splits.json` stores already-prepared question/options/label records but does not retain a per-record source-dataset field.

| Task label in package | Source named in notebook | Task form / label mapping |
|---|---|---|
| sentiment | `stanfordnlp/sst2` | Review text; two choices, negative/positive |
| inference | `facebook/anli` | Premise and hypothesis; three choices, entailment/neutral/contradiction |
| science questions | `allenai/ai2_arc`, `ARC-Challenge` | Multiple-choice grade-school science |
| general knowledge | `cais/mmlu`, `all` | Multiple-choice exam questions |
| word math | `deepmind/aqua_rat`, `raw` | Multiple-choice arithmetic word problems |

The task source code maps source-specific answer fields to integer labels, drops records with invalid labels/options, and deterministically permutes answer options using a seed derived from task and question. The saved split schema contains `id`, `task`, `question`, `options`, and `label`. Prompts include a task description, question, lettered options, and `Answer:`. The saved files do not include raw source examples or source revisions, so source snapshot/version details cannot be verified from this package.

### Split sizes and held-out design

The actual split file and executed notebook output agree on these counts:

| Each task | Train | Validation | Test |
|---|---:|---:|---:|
| Sentiment | 500 | 150 | 250 |
| Inference | 500 | 150 | 250 |
| Science questions | 500 | 150 | 250 |
| General knowledge | 500 | 150 | 250 |
| Word Math | 500 | 150 | 250 |
| **Total across tasks** | **2,500** | **750** | **1,250** |

Only the first four tasks contribute training examples: 2,000 direct records. Word Math’s 500 training examples are explicitly excluded. Validation and test each include all five tasks (750 and 1,250 total). The model-training notebook asserts no overlap of seen-training IDs with validation/test IDs and asserts traces are drawn only from seen-task training IDs.

The original data notebook samples 500 examples per train source and 150/250 per validation/test source with fixed seeds. For SST-2, both validation and test are separately sampled from its source validation partition. The other named source partitions are, in order, ANLI `train_r1/dev_r1/test_r1`, ARC `train/validation/test`, MMLU `auxiliary_train/dev/test`, and AQuA `train/validation/test`. The splits file verifies counts and schema; source dataset contents and exact revisions are not bundled.

### Teacher traces

The original notebook asks Qwen3-4B (the configured teacher; fallback to the base model if teacher is unset) for a short reasoned response ending in `Final answer: X`, with at most 220 generated tokens in that trace-generation code. The source code only accepts a trace when the last parsed final answer matches the label. It selects 345 eligible seen-task training examples, and 345 accepted traces are present: 98 sentiment, 78 inference, 80 science questions, and 89 general knowledge. No Word Math trace is present. The Brier training notebook adds each accepted trace as a second row attached to the matching direct training record. The accepted traces are stored in `traces/train_traces.json` with prompt, reasoning, task, ID, and answer fields.

## 5. Model Architecture and LoRA Configuration

The main Brier notebook explicitly loads `Qwen/Qwen3-1.7B` and sets `local_files_only=True`. Its saved outputs confirm the loaded model, CUDA device, and an NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 1g.24gb. The Brier adapter configuration records `Qwen/Qwen3-1.7B` as its base. The source experiment config names `Qwen/Qwen3-4B` as teacher and `Qwen/Qwen3-0.6B` as fallback, but the executed Brier notebook itself does not generate traces or invoke the fallback. The package does not contain the base model weights or teacher weights.

The adapter uses rank `r=16`, alpha `32`, dropout `0.05`, no LoRA bias, and targets the discovered linear projections `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj`. The checkpoint’s `adapter_config.json` agrees on these target modules and key values. This is a causal-LM PEFT adapter. The adapter weights are stored in `brier_outputs/checkpoints/lora_adapter_brier/adapter_model.safetensors` (69,782,384 bytes); full base-model weights are not part of the package. An exact trainable-parameter count is not recorded in the inspected final notebook outputs or run metadata.

## 6. Brier-Penalty Training Objective

The implementation is in `source/brier_experiment_executed.ipynb`, cell 12 (also in the unexecuted live-latency notebook’s corresponding cell). It computes three terms.

For each example (i), let (z_i) be logits only for the valid answer-letter tokens at the saved `readout_pos`. The tokenizer’s answer-letter IDs are recorded in executed cell 6: A=362, B=425, C=356, D=422, E=468. When examples in a batch have different option counts, slots beyond an example’s `n_options` are masked to (-10^4) before classification softmax. Let (y_i) be the integer gold option and (p_i=mathrm{softmax}(z_i)) over its valid options.

The answer cross entropy is

\[
L_{\mathrm{CE}}=-\frac{1}{B}\sum_{i=1}^B \log p_{i,y_i}.
\]

The one-hot target vector is (q_i), where (q_{i,j}=1) at the gold option and 0 elsewhere. The implementation’s multiclass Brier term sums squared error over options and averages over batch examples:

\[
L_{\mathrm{Brier}}=\frac{1}{B}\sum_{i=1}^B\sum_{j=1}^{K}(p_{i,j}-q_{i,j})^2.
\]

The language-modeling term is the model’s causal LM loss on unmasked labels. For direct-answer rows, all token labels are `-100`, so no LM target exists and the code substitutes zero LM loss. For trace rows, the prompt through `Reasoning:` is masked; reasoning text and the trailing `Final answer:` marker remain supervised. The answer readout classification loss is computed on all rows at the logit position corresponding to the final prompt token (`Answer:`), because the readout position is `len(ids)-1` for the assembled prompt text ending in that marker.

The total batch loss is

\[
L=L_{\mathrm{LM}}+L_{\mathrm{CE}}+\lambda L_{\mathrm{Brier}},\qquad \lambda=1.0.
\]

All three terms are simply added with unit weight on LM and answer CE and the configured Brier coefficient of 1.0. The code computes probabilities from the restricted answer logits in float32. Because the answer IDs are gathered from the answer-position logits, the Brier and CE terms do not use unconstrained full-vocabulary probabilities. The Brier term is not applied to every generated token; it applies to this single answer-position option distribution.

## 7. Training Procedure and Training Results

The main notebook sets seed 2026 across Python, NumPy, PyTorch, and CUDA. It uses two epochs, learning rate (2\times10^{-4}), per-device batch size 1, gradient accumulation 8, maximum sequence length 1,024, fp16 on CUDA, maximum gradient norm 1.0, logging every 10 steps, and saves every 50 steps while retaining the last two checkpoints. Training rows number 2,345 (2,000 direct plus 345 trace-augmented). With batches of one and gradient accumulation of eight, 2,345 rows imply 294 optimizer steps per epoch after rounding up; two epochs imply 588 steps, exactly matching `brier_outputs/trainer/checkpoint-588/trainer_state.json` (`epoch: 2.0`, `global_step: 588`). Checkpoint 550 is an earlier two-epoch-run checkpoint.

The checkpoint state includes optimizer, scheduler, scaler, RNG state, training arguments, and trainer logs. Trainer logs contain composite loss and gradient norm samples; they do not separately log LM, CE, and Brier components, nor validation loss. No separate training validation evaluation or early stopping is recorded. `brier_outputs/metrics/run_metadata.json` reports Python 3.13.5, PyTorch 2.11.0+cu128, CUDA build 12.8, Transformers 5.22.2, PEFT 0.21.2, datasets 5.2.0, and CUDA device. The executed notebook output independently records the GPU as RTX PRO 6000 Blackwell Server Edition MIG 1g.24gb. `environment/python_torch_info.txt` is a different environment record (Python 3.11.18) and `gpu_info.txt` says `nvidia-smi: command not found`; these are not the Brier run’s notebook runtime record.

The final adapter was reused on notebook restart: executed cell 12 prints that training was skipped because an adapter already existed. The checkpoint state supports that the two-epoch training had been completed previously, but this executed notebook run is an evaluation continuation, not a fresh training execution.

## 8. Evaluation Methodology

### Fast and reasoning predictions

The fast path feeds the task prompt through `Answer:` and restricts the next-token logits to valid answer-letter token IDs. It returns the corresponding option probabilities without token generation. The reasoning path creates a prompt ending in `Reasoning:`, greedily generates up to 256 new tokens (`do_sample=False`, cache enabled), appends `Final answer:` to the generated scratchpad, then reads the next-token option distribution. It therefore includes reasoning generation plus a final answer readout. The 256-token maximum is a cap; the live data report 256 generated tokens on average for always-reasoning, indicating the maximum is reached in the recorded benchmark.

### Calibration and metrics

Temperature scaling is fitted separately for fast and reasoning probabilities by minimizing validation negative log likelihood over the four seen tasks only (600 rows). The calibration code transforms probabilities as (p_j^{(T)}=p_j^{1/T}/\sum_k p_k^{1/T}), optimizing λog-temperature on a bounded log interval. The resulting temperatures are 3.5781 fast and 5.6998 reasoning for the original run; 3.3526 fast and 5.6678 reasoning for the main Brier run. Word Math validation is present in predictions but excluded from temperature fitting.

Test metrics use calibrated probabilities. Accuracy is the fraction whose argmax equals the label. NLL is mean (-\log p_{y}). ECE uses 10 equal-width confidence bins and weights the absolute difference between bin accuracy and average confidence by the bin share. Multiclass Brier score is the mean over examples of the sum of squared difference from one-hot labels. Different option counts are zero-padded to the maximum width (five); valid probabilities sum to one over each example’s options.

### Gates and use of test data

The confidence gate’s score is (1-\max_j p_j^{fast}); it escalates when that score reaches a threshold. The learned gate predicts a rescue label: fast is wrong and reasoning is correct. Its features are raw fast max probability, margin between the largest and second-largest raw probability, entropy, option count, and the fast hidden state. In the Brier notebook, it is fit using a 75/25 train/holdout split of 600 seen-task validation examples (`random_state=2026`), with a StandardScaler and balanced logistic regression; it is not refit on all 600 after holdout assessment. The saved execution reports 56 rescue examples (9.3%), holdout accuracy 0.86 and AUROC 0.7363. These are validation-split statistics, not test outcomes.

The offline sweeps in `gate_sweeps_brier.json` evaluate 101 thresholds for each gate on the test rows and plot accuracy against escalation rate, generated tokens, and saved prediction time. The “required rate” summary in `headline_escalation_rates_brier.json` also searches desired escalation fractions using test accuracy. These are test-set-derived descriptive curves/rates and cannot support an unbiased claim that a selected policy would attain that rate prospectively. By contrast, the live benchmark chooses thresholds on seen-task validation rows to be within one percentage point of always-reasoning validation accuracy, freezes them, then applies them to the test set. It records confidence threshold 0.37 and learned threshold 0.99.

The five concepts are distinct:

| System | What it does | Whether reasoning is generated |
|---|---|---|
| Fast model response | Reads answer-letter distribution immediately after `Answer:` | No |
| Reasoning/escalated response | Greedily generates scratchpad, then reads distribution after `Final answer:` | Yes, up to 256 tokens |
| Confidence-gated system | Uses calibrated fast max probability to decide if the reasoning tail runs | Only for escalated cases |
| Learned-gate system | Uses rescue-probability model on fast confidence/hidden features | Only for escalated cases |
| Reasoning-only baseline | Runs the reasoning path for every request | Yes for every example |

## 9. Calibration Analysis

The Brier temperature files show substantial softening of raw distributions: (T>1) for both fast and reasoning. The exact fitted values are in `brier_outputs/metrics/temperatures.json` and the original values in `metrics/temperatures.json`. Test ECE is lower for Brier reasoning than fast overall (0.0326 versus 0.0786), while test NLL and Brier are also lower for reasoning overall. This pattern is not uniform by task: Brier reasoning ECE is worse than fast on sentiment (0.0587 vs 0.0400), science (0.1362 vs 0.0853), general knowledge (0.0851 vs 0.0831), and Word Math (0.1572 vs 0.1144); it is better on inference (0.1081 vs 0.1443). “Better calibration” depends on metric and task; accuracy and calibration are not interchangeable.

No standalone reliability diagram is saved in the Brier plot directory. The task gate plots show accuracy, not probability reliability. The 10-bin ECE implementation and metrics are present; bin counts and calibration curves are not separately saved. Since temperatures are fitted on seen-task validation only, held-out Word Math receives temperatures transferred from other tasks; the package does not demonstrate that this calibration transfers reliably to Word Math.

## 10. Brier Score Results

The following values are from `brier_outputs/metrics/brier_results.json` / `brier_final_table.csv` and were checked directly against `brier_test_calibrated.json`. All are calibrated test probabilities; each task has 250 examples.

| Task | Fast accuracy | Reason accuracy | Fast Brier | Reason Brier | Fast ECE | Reason ECE |
|---|---:|---:|---:|---:|---:|---:|
| Sentiment | 0.940 | 0.940 | 0.0965 | 0.1142 | 0.0400 | 0.0587 |
| Inference | 0.548 | 0.664 | 0.5881 | 0.5127 | 0.1443 | 0.1081 |
| Science questions | 0.832 | 0.868 | 0.2500 | 0.2553 | 0.0853 | 0.1362 |
| General knowledge | 0.560 | 0.608 | 0.5542 | 0.5587 | 0.0831 | 0.0851 |
| Word Math (held out) | 0.272 | 0.632 | 0.8089 | 0.4906 | 0.1144 | 0.1572 |
| **Overall** | **0.6304** | **0.7424** | **0.4595** | **0.3863** | **0.0786** | **0.0326** |

Reasoning helps overall accuracy by 11.20 percentage points and reduces overall Brier score by 0.0732 relative to fast-only. It improves accuracy most clearly for held-out Word Math (+36.0 points) and inference (+11.6 points). General knowledge accuracy improves by 4.8 points but both Brier and NLL are slightly worse. Science accuracy improves by 3.6 points with slightly worse Brier/ECE but lower Brier than its fast value only narrowly. Sentiment accuracy is tied and fast has the lower Brier. These results describe this fixed test set; no paired significance analysis is provided.

Comparison to the original run, based on `comparison_original_vs_brier.csv` (and independently checked metrics), is mixed. Brier fast overall accuracy/Brier are 0.6304/0.4595 versus original 0.6280/0.4715; reasoning values are 0.7424/0.3863 versus 0.7400/0.3889. The aggregate changes are small and cannot be assigned statistical significance. At task level, Brier reasoning improves Word Math accuracy from 0.608 to 0.632 but is lower on inference (0.664 vs 0.680) and science (0.868 vs 0.872). The two Brier runs (one-epoch backup and two-epoch main) also differ; they must not be merged. The one-epoch backup overall fast/reasoning accuracies are 0.6336/0.7328 and Brier scores 0.4539/0.3791.

## 11. Confidence-Based Gate Analysis

In the offline test sweep, the confidence gate curve generally rises with escalation. In the overall plot, it starts at fast-only 0.6304 and approaches reasoning-only 0.7424 as escalation reaches 100%; it exceeds the reasoning endpoint slightly over a middle region (peak visually around 0.746 at roughly 0.55–0.75 escalation). Such a test-sweep peak reflects selecting among test confidence-ranked subsets and is descriptive, not a validation-selected operating point. The inference and Word Math curves show large gains at increasing escalation; sentiment has only a small possible gain because fast and reasoning accuracy are both 0.94. Science and general knowledge gain modestly and show plateaus/non-monotonic steps.

For the actual live benchmark, threshold 0.37 is selected from seen-task validation and means escalating when calibrated fast confidence is at most approximately 0.63. On the measured test subset, the confidence gate escalates 37.21% of examples, scores 0.7306 accuracy, ECE 0.0452, NLL 0.7471 and Brier 0.3877. It gets close to reasoning-only accuracy while using far fewer reasoning calls, but is slower than fast-only: mean latency 2.734 seconds, median 0.0333 seconds, P95 7.447 seconds. The high mean and P95 coexist with a low median because the non-escalated majority are fast and the escalated minority incur long generation.

## 12. Learned Gate Analysis

The learned classifier is a balanced logistic regression over standardized fast features, trained to predict *whether reasoning would correct a fast error*. The saved validation holdout AUROC is 0.7363. At a threshold of 0.5 in the offline overall test sweep, it escalates 9.68% of test examples and has accuracy 0.6600; the curve is worse than confidence gating over much of the escalation range and approaches reasoning-only only at 100% escalation. By task, Word Math learned-gate accuracy can be substantially below fast-only at low-to-moderate escalation, consistent with poor transfer of a gate trained only on seen tasks.

The live threshold of 0.99 is selected on seen validation. It escalates 12 of 1,247 measured requests (rate 0.00962), yielding accuracy 0.6327, ECE 0.0780, NLL 0.8766, Brier 0.4588, mean 0.1032 s, median 0.0325 s and P95 0.0349 s. It gives up little or no measured accuracy versus fast-only, and remains dramatically below reasoning-only. The mean is about 0.10 seconds even though most requests take around 0.03 seconds due to the small number of slow escalations. The method uses a rescue label whose construction requires both fast and reasoning validation outcomes; the live system can only compute the learned gate from fast features, then optionally reason. This is a valid training-time target, but performance depends on transfer from seen-task validation to held-out Word Math.

The file `brier_outputs/metrics/learned_gate_brier.pkl` is the serialized pipeline created by executed notebook cell 20. Its model structure and feature recipe are supported by that code; no additional independent diagnostics beyond the saved holdout accuracy/AUROC were found.

## 13. Gate Sweep Analysis

`gate_sweeps_brier.json` contains 202 entries per task: 101 thresholds for `threshold` and 101 for `learned`. It stores accuracy, ECE, NLL, Brier, escalation rate, average generated tokens, and average seconds. Both gate curves are evaluated on test rows. The offline sweep timing uses per-example `seconds` saved by `infer_one`, not a live routed-request benchmark; do not equate it to section 14.

`headline_escalation_rates_brier.json` uses a confidence-ranked endpoint search over test rows to find a rate that comes within 1 or 3 percentage points of test reasoning accuracy. For the overall Brier test set, it reports 0.40 escalation to get within 1 point and 0.26 to get within 3 points. These values differ from the live confidence gate’s 0.372 rate because the methods differ (discrete 1%-spaced desired fractions and test-derived selection versus a 101-threshold validation-selected operating point). These headline summaries are test-adaptive and should not be described as prospective estimates.

The Brier and original gate comparison plots show the Brier confidence curve above the original curve for much of the overall and science range, while the original confidence curve can be higher on inference at high rates. Word Math Brier curves tend to be above original, but both rise slowly from low fast-only accuracy. Learned curves are noisy and often lower than threshold curves. The comparisons are generated from the corresponding test sweeps and are descriptive only.

## 14. Live Latency Benchmark Methodology

The implementation is in cells 22–24 of the Brier notebook. It first selects confidence and learned thresholds on the 600 seen-task validation rows to be within one accuracy percentage point of validation reasoning-only performance. It then warms up the first three test examples with a fast pass and reasoning tail; those examples are excluded from live-gate summaries. CUDA synchronization brackets timed model work.

The fast pass includes prompt construction/tokenization, model forward, restricted probability readout, and transfer of the hidden state to CPU. The reasoning tail includes reasoning prompt tokenization, greedy generation up to 256 tokens, decoding the scratchpad, tokenizing the augmented prompt, a final forward pass, restricted answer readout, and CUDA synchronization. The routed request also records gate-decision CPU time. A single reasoning tail is run when either policy asks for escalation and can be reused to calculate both policies’ outcomes. Per-policy routed latency is fast-pass plus gate decision plus tail if that policy escalates. Fast-only latency is just the fast pass; it does not incur gate decisions in the code’s stored policy latency.

Reasoning-only is separately timed from a reasoning prompt and does not run a fast pass; it is not the same as confidence-gate latency. It uses a separate warm-up and the saved summary reports the same 1,247 measured requests. The raw files `live_gate_latency_test.json` and `reasoning_only_latency_test.json` each contain 1,247 records. The summary says three warm-ups excluded from the 1,250 test set. The live files include actual per-example generated tokens, forward calls, decisions, and measured latency fields; summary values are aggregate means/medians/P95s.

## 15. Latency Results and Accuracy-Latency Trade-offs

Values from `live_latency_comparison.csv` and `live_latency_summary.json`:

| Policy | Accuracy | Escalation | Avg latency (s) | Median (s) | P95 (s) | Avg generated tokens |
|---|---:|---:|---:|---:|---:|---:|
| Fast only | 0.6295 | 0% | 0.0324 | 0.0320 | 0.0340 | 0.0 |
| Confidence gate | 0.7306 | 37.21% | 2.7340 | 0.0333 | 7.4471 | 95.26 |
| Learned gate | 0.6327 | 0.96% | 0.1032 | 0.0325 | 0.0349 | 2.46 |
| Reasoning only | 0.7424 | 100% | 7.3406 | 7.3242 | 7.5152 | 256.0 |

The confidence route recovers most of the reasoning-only accuracy while reducing average latency by about 4.61 seconds and P95 by about 0.068 seconds versus reasoning-only; its P95 remains close to reasoning because escalated requests take the expensive path. Relative to fast-only, it adds 0.1010 accuracy at roughly 2.70 additional average seconds. The learned gate’s low escalation has mean latency 0.1032 seconds and nearly fast-only accuracy, so this operating point does not deliver the intended accuracy recovery. Reasoning-only takes roughly 7.34 seconds on average and generates 256 tokens on average in the benchmark.

There are methodological comparability limits: routed and fast-only values are measured within the live pass code; reasoning-only is measured independently. The benchmark runs one reasoning tail if either gate requests it, not a separate tail for each policy. Request-level live timing includes the shared tail only where applicable, but its saved `request_elapsed_seconds` is not the same as the policy latency summary. The benchmark is one machine/session and reports no repeated runs or uncertainty bounds. The confidence gate’s accuracy (0.7306) is below reasoning-only (0.7424), as expected for selective routing, but the test set does not permit a general latency guarantee.

## 16. Detailed Interpretation of Every Plot

All 14 PNGs in `brier_outputs/plots/` were opened and visually inspected. Six are three-panel per-task/overall gate sweeps, six compare original and Brier escalation-accuracy curves, and two compare live accuracy to latency. No other plot files are present in the package inventory.

### Per-task and overall Brier gate plots

Each `gate_brier_<task>.png` has accuracy on the y-axis and three x-axes across panels: escalation rate, generated tokens per example, and wall seconds per example. Blue is the confidence threshold gate; orange is the learned gate; gray dashed is fast-only accuracy; black dotted is reasoning-only accuracy. The curves come from saved test predictions and offline timing values, not the live benchmark.

- **`gate_brier_overall.png`:** both curves start at fast-only 0.6304 and reach reasoning-only 0.7424 when all examples escalate. Confidence rises quickly and is above the reasoning endpoint through a broad middle-to-high escalation range, peaking visually around 0.746. Learned routing rises more gradually and stays below confidence for most rates. This supports that confidence ranking is more useful on this test set, while also showing that the maximum test-sweep point is not a valid selected-policy estimate.
- **`gate_brier_sentiment.png`:** fast and reasoning endpoints coincide at 0.94. The confidence curve reaches 0.952 at low escalation before returning to 0.94. The learned curve reaches about 0.948 early and declines gradually. There is little accuracy headroom, and small count changes create the visible steps.
- **`gate_brier_inference.png`:** endpoints are 0.548 and 0.664. Both curves trend upward; confidence is usually higher through much of the range, with irregular steps, and approaches reasoning accuracy only at high escalation. This supports meaningful benefit from additional reasoning on inference, at additional latency.
- **`gate_brier_science_questions.png`:** endpoints are 0.832 and 0.868. Confidence rises to a peak near 0.88 around one-third escalation and then plateaus/declines toward the reasoning endpoint. The learned curve rises less and remains below reasoning until full escalation. The peak over the reasoning baseline is again test-subset selection, not evidence of a prospective gate beating reasoning-only.
- **`gate_brier_general_knowledge.png`:** endpoints are 0.560 and 0.608. Confidence moves irregularly, briefly exceeds the reasoning endpoint, then fluctuates around 0.60–0.61. Learned routing peaks near 0.596 at low escalation, dips, and only reaches reasoning at full escalation. This agrees with the modest endpoint accuracy difference and noisy small-sample subset behavior.
- **`gate_brier_word_math.png`:** endpoints are 0.272 and 0.632. Accuracy rises fairly steadily with escalation for both policies. Learned is above threshold for some low/middle rates, then converges; neither stays far above the other. This supports that reasoning is highly valuable on the held-out test task, but the curves are built from test rankings and do not establish gate generalization.

In every three-panel figure, the token and time panels show the same accuracy values against increasing resource consumption. The overall confidence curve gains accuracy at substantially lower token/time than always reasoning over a middle region; Word Math requires more routing to approach the reasoning endpoint. The x-axis labelled wall seconds in these plots is generated from saved prediction timings, whereas section 14 is the live benchmark.

### Original-versus-Brier comparison plots

Each `gate_compare_<task>.png` plots test accuracy versus escalation rate. Dashed blue/orange are original threshold/learned curves; solid blue/orange are Brier threshold/learned curves. The plots contain no latency axis.

- **`gate_compare_overall.png`:** Brier threshold is above original threshold across much of the middle range and both converge near their reasoning endpoints (~0.742 vs ~0.740). The learned curves are close and cross; Brier learned ends at 0.7424 and original at 0.740. This is consistent with small aggregate endpoint differences and provides no statistical uncertainty.
- **`gate_compare_sentiment.png`:** original threshold reaches roughly 0.952 over a wider escalation range than Brier threshold; both end at their respective reasoning accuracy (0.944 original, 0.940 Brier). Learned curves are near 0.94–0.948. This does not show a consistent advantage for Brier on this task.
- **`gate_compare_inference.png`:** the original curves are higher at larger escalation rates and end at 0.680, versus 0.664 for Brier. At low rates the curves are interleaved. This visually agrees with the metrics table showing better original reasoning accuracy on inference.
- **`gate_compare_science_questions.png`:** Brier threshold reaches a higher local peak (~0.88) than original threshold, while their all-reasoning endpoints are 0.868 and 0.872 respectively. Learned curves are close at low rates and Brier ends lower. The slight differences are descriptive.
- **`gate_compare_general_knowledge.png`:** solid Brier threshold tends to exceed dashed original threshold at some higher rates; Brier learned rises smoothly to 0.608, while original learned finishes at 0.596. This broadly matches the Brier reasoning accuracy increase, but the test-sweep curve is not a causal or significance test.
- **`gate_compare_word_math.png`:** both Brier curves lie above original through much of the middle-to-high escalation range and end at 0.632 versus original 0.608. This is consistent with the Brier run’s higher held-out reasoning endpoint; the split is still one test sample.

### Live accuracy-latency plots

- **`accuracy_vs_average_latency_brier.png`:** x-axis is average response latency in seconds; y-axis is accuracy. The four points are fast-only, reasoning-only, confidence gate, and learned gate from the live summary. Confidence routing sits at ~2.73 seconds / 0.731 accuracy between fast-only (~0.032 s / 0.630) and reasoning-only (~7.34 s / 0.742). Learned is near fast-only (~0.103 s / 0.633). This supports a useful confidence-gate trade-off and limited learned-gate benefit at its chosen threshold.
- **`accuracy_vs_p95_latency_brier.png`:** the y-axis is accuracy and x-axis P95 response latency. The points show learned and fast-only both near 0.03–0.035 seconds P95, confidence near 7.45 seconds, and reasoning-only near 7.52 seconds. The confidence gate’s mean improves substantially over fast-only, but its tail latency is nearly the reasoning-only tail. Some labels overlap near the lower-left points, so precise values are better read from the CSV table.

The plots do not include error bars, sample-level distributions, confidence intervals, or repeated benchmark runs. The six gate-comparison figures and the per-task plots use the test-set sweeps, so their apparent local peaks should not be used to select thresholds.

## 17. Held-Out Word Math Evaluation

Word Math’s 500 training records are intentionally excluded; the 150 validation examples are not used in temperature/gate fitting, and the 250 test examples are evaluated. On the main Brier test set, fast accuracy is 0.272 and reasoning accuracy 0.632; Brier scores are 0.8089 and 0.4906. The original run is 0.256 fast / 0.608 reasoning, with Brier 0.8193 / 0.4892. Thus reasoning materially improves accuracy over fast-only on this held-out task, while the Brier-trained run has slightly higher reasoning accuracy than original and nearly the same reasoning Brier score.

This is evidence only for performance on these 250 saved examples. The temperatures and learned gate were fitted using seen tasks, and the learned gate’s held-out-task sweep is notably weak at moderate escalation. No multiple test samples, task-level uncertainty, source-version audit, or further held-out task is available. Do not infer broad mathematical reasoning generalization from this one task and split.

## 18. Technical Implementation Details

Important code locations in `source/brier_experiment_executed.ipynb`:

| Notebook section | Cell | Evidence |
|---|---:|---|
| Configuration / seed / device | 2 | Model name, seed, epochs, batch settings, device and dtype |
| Load splits and trace checks | 4 | Task counts, exclusions, overlap assertions |
| Prompt, model loading, answer tokens | 6 | Prompt text, restricted letter IDs, forward helper |
| Fast/reasoning inference and saving | 8 | Greedy generation, 256-token cap, saved per-row fields |
| Mixed direct/trace dataset | 10 | Label masking, readout position, 2,345 training rows |
| LoRA and custom loss | 12 | Adapter modules, CE/Brier/LM total loss, training args |
| Calibration and test metrics | 14, 16, 18 | Temperature fitting, metric definitions, test result writing |
| Learned gate | 20 | Rescue target, feature vector, validation holdout and pickle |
| Offline sweeps / plots | 21 | Test-set curves for accuracy, tokens and saved seconds |
| Live benchmark | 22–24 | Validation threshold selection, warm-up, timing and summary |
| Run metadata | 29 | Recorded settings and versions |

The Brier adapter `README.md` and checkpoint configs are included. `SHA256SUMS.txt` hashes selected original data, environment, source notebook, trace, prediction and metrics files, but not every artifact in `brier_outputs/`; it provides partial integrity evidence only.

## 19. Consistency and Reproducibility Audit

### Agreements independently checked

- `data/splits.json`, notebook cell 4 output, run metadata, and prediction counts agree on 500/150/250 per task, 2,000 seen-task training records, 750 validation records, and 1,250 test records.
- Trace file and run metadata agree on 345 accepted traces; trace tasks cover only the four seen tasks.
- The Brier test predictions contain 1,250 unique IDs (250 per task). Recomputed Brier score and accuracy from calibrated predictions match `brier_results.json` and `brier_final_table.csv` for every task and overall.
- Applying the original saved temperatures to original `stage5_test.json` reproduces the original reported accuracy and Brier values in `metrics/results.json` for all tasks and overall. This is necessary because the original package has no saved calibrated test prediction file.
- Adapter target modules and key LoRA values match `adapter_config.json`. Checkpoint state confirms epoch 2, 588 updates, consistent with the row count and gradient accumulation.
- The live latency arrays and summary both use n=1,247, consistent with three warm-up examples removed from 1,250 test examples. Summary mean/median/P95 values agree with the comparison CSV.
- The executed notebook includes saved outputs for evaluation, gate fitting, live latency and final metadata, and contains no notebook output cells of type error. The final SLURM output reports completion.

### Discrepancies, caveats, and incomplete evidence

- **Epoch note mismatch:** `environment/experiment_config.txt` describes the Brier experiment as one epoch. The main executed notebook says two epochs, run metadata says 2, trainer state reaches epoch 2/global step 588, and `run_brier_latency.sbatch` launches the two-epoch live-latency notebook. The one-epoch backup has its own checkpoint at epoch 1/global step 294 and its own metrics. The environment note is stale or refers to the backup; the artifacts support two epochs for the main run.
- **Offline gate sweeps use test data:** `gate_sweeps_brier.json`, all gate sweep plots, and `headline_escalation_rates_brier.json` calculate test-set behavior across threshold/rate choices. Treat them as exploratory descriptions, not held-out evaluation of a preselected threshold. The live benchmark’s separate threshold selection is validation-only.
- **Metric file coverage:** original metrics include calibrated test metrics, but original calibrated test predictions are absent. The values are independently reconstructed by applying the saved temperatures to `stage5_test.json`; there is no original `stage5_test_calibrated.json` in the inspected inventory.
- **Prediction write errors in notebook output:** executed evaluation cells log intermittent `[Errno 14] Bad address` during atomic-save retries, then print “Completed” and show full result summaries. The final saved prediction files parse, have expected counts, and reproduce metrics. This is a recorded transient storage issue, not evidence of missing prediction rows in final artifacts.
- **Intermediate failed logs:** earlier SLURM stderr files include failures (including inability to retrieve Hugging Face files in an offline/cache context). The later job 18363 reports successful completion, so the package records both failed attempts and a successful final run. Do not imply every logged attempt succeeded.
- **Config/runtime drift:** `environment/python_torch_info.txt` reports Python 3.11.18, whereas Brier `run_metadata.json` and notebook outputs report Python 3.13.5 and Transformers/PEFT versions. The latter is the main Brier run record; the environment files appear to document another stage/environment.
- **Gate fitting and held-out shift:** learned gate training excludes Word Math by design. Its test performance on Word Math is therefore a transfer evaluation, not an in-domain learned-gate evaluation.
- **No uncertainty analysis:** no repeated random seeds, bootstrap intervals, paired tests, significance tests, or hardware repeat measurements are present.
- **Source provenance limits:** dataset identifiers/partitions are in notebook source, but raw datasets, immutable revisions and exact post-filtering audit tables are not bundled. The current `data/splits.json` does preserve actual selected examples and labels.
- **Trainable parameter count and loss decomposition:** no captured final trainable parameter count or per-component loss history was found. The composite training loss is logged but cannot be decomposed after the fact from present trainer state.
- **Original project code status:** source notebooks include paths from an earlier scratch project and are not standalone scripts. The main Brier notebook documents its package-root detection and uses local cached weights; exact base-model snapshot revision is only shown in the SLURM script’s cache path, not adapter metadata.

## 20. Limitations and Unverified Aspects

This is a single fixed split and one main training seed. Results are task-balanced by construction (250 test examples per task), so the overall metric is the equally weighted average across the five task groups, not a natural deployment prevalence estimate. The Brier loss coefficient of 1.0 is not accompanied by a coefficient sweep. No Brier-free matched two-epoch rerun under the exact same source/runtime and seed is supplied as a direct ablation beyond the original experiment.

Temperature calibration and learned-gate training both use seen-task validation information; held-out Word Math is deliberately excluded. The offline sweeps then use test labels and should not be mistaken for a validation-selected gate. The live gate is selected correctly on seen-task validation, but a single resulting threshold and one live test benchmark do not show stability across hardware, workload, or seeds.

The live latency values include tokenization, generation, decoding, selected forward operations, and synchronization as described, but not full serving infrastructure, queuing, network transport, model loading, batching, concurrency, or cold-start deployment. The reasoning token count saturates at the configured 256 cap in the average and may indicate truncation rather than naturally completed reasoning. No correctness or trace-quality review beyond answer labels is stored.

The report cannot verify source dataset versions, exact teacher generation environment, full base model snapshot files, complete trainable parameter count, per-loss-component training curves, or statistical significance. No result is fabricated to fill these gaps.

## 21. Overall Findings and Conclusions

The saved main Brier run is a coherent two-epoch experiment with matching split counts, prediction counts, adapter configuration and checkpoint step count. Its answer-position Brier loss is implemented as described and its calibrated test metrics can be independently reproduced from the saved probabilities.

Reasoning-only substantially outperforms fast-only overall and especially on held-out Word Math, while costing far more inference time. The validation-selected confidence gate captures much of this accuracy on the measured test subset at a 37% escalation rate, although its P95 is close to reasoning-only. The validation-selected learned gate is conservative at the selected 0.99 threshold and achieves almost fast-only accuracy. Offline gate curves suggest confidence ranking can be effective on this particular test set, but their many threshold choices are evaluated on test data and must remain descriptive.

The Brier run’s aggregate test scores are slightly better than the original in some metrics, but task-level changes are mixed and the differences are not significance-tested. These artifacts do not establish that the Brier term causes a general improvement in accuracy or calibration. The clearest supported conclusion is that selective reasoning can trade latency for accuracy in this experiment, with threshold confidence routing more successful than the learned rescue gate at its validation-selected operating point.

## 22. Complete Inventory of Important Project Files

### Root and execution records

- `run_brier_latency.sbatch` — SLURM execution script for the two-epoch live-latency notebook, offline model cache checks, GPU preflight and notebook execution.
- `slurm_brier_18194.out/.err`, `slurm_brier_18231.out/.err`, `slurm_brier_18236.out/.err`, `slurm_brier_18319.out/.err`, `slurm_brier_18357.out/.err`, `slurm_brier_18358.out/.err`, `slurm_brier_18363.out/.err` — execution logs; later job 18363 reports successful completion; earlier stderr logs include failures.
- `SHA256SUMS.txt` — hashes for selected original-package files; not a checksum manifest for every Brier output.

### Source notebooks

- `source/current_jev.ipynb` — original source data construction, task preprocessing, teacher trace generation, and Brier-free readout training baseline. Its project path refers to an earlier scratch directory.
- `source/brier_experiment_executed.ipynb` — fully executed two-epoch Brier notebook with saved predictions, test metrics, gate curves, live latency results and outputs.
- `source/brier_experiment_with_live_latency.ipynb` — source notebook submitted by the SLURM job for execution.
- `source/brier_experiment_with_live_latency_before_cwd_fix.ipynb` — earlier variant; its code assumes different working-directory behavior.
- `source/brier_experiment_with_live_latency_original_backup.ipynb` — preserved original variant of the live-latency notebook.

### Data and environment

- `data/splits.json` — prepared train/validation/test records for five tasks.
- `traces/train_traces.json` — 345 accepted teacher reasoning traces from seen-task training data.
- `environment/experiment_config.txt` — model/data/training configuration note; contains the one-epoch Brier discrepancy described above.
- `environment/python_torch_info.txt`, `environment/gpu_info.txt`, `environment/pip_freeze.txt` — environment records whose versions do not fully match the main Brier notebook metadata.

### Original experiment metrics and predictions

- `metrics/results.json`, `metrics/final_table.csv` — original test metrics and compact table.
- `metrics/temperatures.json` — original fast/reasoning calibration temperatures.
- `metrics/gate_sweeps.json`, `metrics/headline_escalation_rates.json` — original test-derived gate sweeps and required-rate summaries.
- `predictions/stage0_val.json`, `predictions/stage0_test.json` — original/base-model validation and test predictions.
- `predictions/stage2_val.json` — tuned-model validation predictions before calibration.
- `predictions/stage3_val_calibrated.json` — calibrated validation predictions.
- `predictions/stage5_test.json` — original tuned-model test predictions before calibration; original metrics reproduced by applying saved temperatures.

### Main two-epoch Brier output

- `brier_outputs/metrics/brier_results.json`, `brier_final_table.csv` — Brier-run task and overall test metrics.
- `brier_outputs/metrics/comparison_original_vs_brier.csv` — side-by-side original and Brier metrics.
- `brier_outputs/metrics/temperatures.json`, `run_metadata.json` — Brier calibration and run configuration/runtime metadata.
- `brier_outputs/metrics/gate_sweeps_brier.json`, `headline_escalation_rates_brier.json` — test-derived offline gate curves and escalation summaries.
- `brier_outputs/metrics/learned_gate_brier.pkl` — fitted validation learned-gate pipeline.
- `brier_outputs/metrics/live_gate_latency_test.json`, `reasoning_only_latency_test.json`, `live_latency_summary.json`, `live_latency_comparison.csv` — per-example and aggregate live latency artifacts.
- `brier_outputs/predictions/brier_val.json`, `brier_val_calibrated.json`, `brier_test.json`, `brier_test_calibrated.json` — Brier fast/reasoning predictions before and after temperature calibration.
- `brier_outputs/checkpoints/lora_adapter_brier/` — adapter config/weights, tokenizer files and README.
- `brier_outputs/trainer/checkpoint-550/`, `checkpoint-588/` — trainer checkpoints; checkpoint 588 is the completed two-epoch state.
- `brier_outputs/plots/` — six per-task/overall gate sweeps, six original-versus-Brier comparisons, and two live accuracy-latency plots; all 14 were visually inspected.

### One-epoch Brier backup

- `brier_outputs_one_epoch_backup/metrics/` — separate one-epoch metrics, temperatures, and comparison files.
- `brier_outputs_one_epoch_backup/predictions/` — one-epoch fast/reasoning validation/test predictions, calibrated and raw.
- `brier_outputs_one_epoch_backup/checkpoints/lora_adapter_brier/` and `trainer/checkpoint-294/` — one-epoch adapter and trainer state; checkpoint state reports epoch 1 and 294 steps.

### Report creation note

The root report path `Brier_Experiment_Complete_Analysis.md` did not exist before this analysis and has been created as the sole new workspace file.
