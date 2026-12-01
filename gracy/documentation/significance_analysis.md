# Statistical Significance of the LOTO Results

Reproduce with `python gracy/scripts/significance_tests.py`. The script writes `gracy/results/significance_tests.csv`.

## What "significant" means here

A difference counts as **significant** when it is unlikely to be explained by chance alone. We take that to mean `p < 0.05`, or a 95% interval that excludes "no difference". This study has two separate sources of chance, and each one gets its own test:

| Noise source | What varies | Test used |
| :--- | :--- | :--- |
| Validation split | Seeds 2026–2030 redraw the 30 / 75 / 45 `val_temp` / `val_gate_train` / `val_thresh` split. Temperature, gate and τ* are refit each time. The test set is fixed. | Welch t-test across the 5 seeds (`robustness_multiseed.csv`) |
| Test-set sampling | Which 250 questions per task happened to be drawn | 95% CI for rescue ROC-AUC using the Hanley & McNeil (1982) standard error (`threshold_eval_detailed.csv`, seed 2026) |

A claim is strongest when it passes both tests. A seed-level p-value alone only shows that a result is robust to the validation split, because all seeds share the same test questions.

**Rule of thumb for accuracy.** On 250 questions, a single accuracy near 60% has a 95% CI of about ±6 pts. So two gates evaluated independently would need to differ by roughly 8–9 pts before the gap is clearly real. A paired McNemar test on per-question predictions (`stage5_test.json`) is more sensitive, but those per-question outputs are not in the tracked CSVs, so it has not been run.

## Results

| Comparison (rescue ROC-AUC) | 5-seed mean ± sd | Δ | p (seeds) | Test 95% CI (seed 2026) | Reading |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Sentiment: B vs A | 0.690 ± 0.057 vs 0.907 ± 0.057 | −0.22 | 0.0003 | 0.41–0.94 vs 0.58–1.00 | Robust across splits, but only 5 test rescues, so the test set cannot confirm it |
| Inference: C vs A | 0.620 ± 0.059 vs 0.697 ± 0.032 | −0.08 | 0.042 | 0.58–0.76 vs 0.66–0.83 | Borderline real drop |
| Science: D vs A | 0.786 ± 0.054 vs 0.775 ± 0.056 | +0.01 | 0.75 | 0.72–0.96 vs 0.71–0.95 | No difference, so it transfers |
| General knowledge: E vs A | 0.705 ± 0.032 vs 0.670 ± 0.034 | +0.04 | 0.12 | 0.54–0.79 vs 0.50–0.75 | No difference, so it transfers |
| Word math vs 0.5 (A / B / C / D / E) | 0.451 / 0.461 / 0.419 / 0.466 / 0.513 | −0.08 to +0.01 | .021 / .021 / <.001 / .058 / .53 | All CIs include 0.5 except C (0.35–0.50) | Never above chance; only C is reliably below it |

Accuracy at matched 20% escalation on the excluded task differs by only −2.2 to +0.4 pts between the LOTO gate and Config A. Seed p-values: sentiment 0.003 (−0.8 pts), inference 0.053, science 0.59, general knowledge 0.69. All of these gaps fall inside the ±6-pt test-set noise, so **the H1 and H2 verdicts rest on ROC-AUC, not on single-task accuracy gaps**.

## Implications for the written claims

- "Inference does not transfer" holds at the seed level (p = 0.04), but the test-set CIs overlap. Report it as a borderline drop.
- "Word math is below chance" is too strong for configs A, B, D and E. The defensible claim is "never above chance".
- The fixed threshold τ* is unstable across seeds: the escalation-rate std at τ* is 0.03–0.16 overall and up to 0.37 on word math. Matched-escalation accuracy is stable (std 0.4–0.6 pts at 20% overall), so it is the better basis for comparing gates.
