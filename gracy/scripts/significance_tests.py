#!/usr/bin/env python3
"""Significance checks for the JEV LOTO gate study.

Two independent sources of noise are tested:
1. Validation-split sensitivity: Welch t-test across the 5 partition seeds
   (results/robustness_multiseed.csv). The test set is fixed across seeds, so this
   does NOT capture test-set sampling noise.
2. Test-set sampling noise: 95% CI for rescue ROC-AUC on the seed-2026 test set
   using the Hanley & McNeil (1982) standard error
   (results/threshold_eval_detailed.csv).

Writes results/significance_tests.csv.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

N_SEEDS = 5
LOTO = {
    "B_excl_sentiment": "sentiment",
    "C_excl_inference": "inference",
    "D_excl_science": "science questions",
    "E_excl_general_knowledge": "general knowledge",
}
CONFIGS = ["A_all_seen", *LOTO]


def hanley_mcneil_se(auc: float, n_pos: int, n_neg: int) -> float:
    q1 = auc / (2 - auc)
    q2 = 2 * auc**2 / (1 + auc)
    var = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc**2) + (n_neg - 1) * (q2 - auc**2)) / (n_pos * n_neg)
    return float(np.sqrt(var))


def welch(m1: float, s1: float, m2: float, s2: float, n: int = N_SEEDS) -> tuple[float, float, float]:
    v1, v2 = s1**2 / n, s2**2 / n
    se = np.sqrt(v1 + v2)
    t = (m1 - m2) / se
    df = (v1 + v2) ** 2 / (v1**2 / (n - 1) + v2**2 / (n - 1))
    return float(t), float(df), float(2 * stats.t.sf(abs(t), df))


def test_auc_ci(thresh: pd.DataFrame, cfg: str, group: str) -> tuple[float, float, float]:
    row = thresh[(thresh.policy == "learned_gate_val_tau") & (thresh.config_id == cfg) & (thresh.eval_group == group)].iloc[0]
    auc, n_pos = float(row.gate_rescue_roc_auc), int(row.true_rescue_count)
    se = hanley_mcneil_se(auc, n_pos, int(row.n) - n_pos)
    return auc, auc - 1.96 * se, min(1.0, auc + 1.96 * se)


def main() -> None:
    res = Path(__file__).resolve().parents[1] / "results"
    rob = pd.read_csv(res / "robustness_multiseed.csv").set_index(["config_id", "eval_group"])
    thresh = pd.read_csv(res / "threshold_eval_detailed.csv")
    rows = []

    # LOTO gate vs Config A on the excluded task
    for cfg, task in LOTO.items():
        a, l = rob.loc[("A_all_seen", task)], rob.loc[(cfg, task)]
        for metric in ("roc_auc", "acc_at_20pct"):
            t, df, p = welch(l[f"{metric}_mean"], l[f"{metric}_std"], a[f"{metric}_mean"], a[f"{metric}_std"])
            entry = {
                "comparison": f"{cfg} vs A_all_seen", "eval_group": task, "metric": metric,
                "loto_mean": l[f"{metric}_mean"], "loto_std": l[f"{metric}_std"],
                "ref_mean": a[f"{metric}_mean"], "ref_std": a[f"{metric}_std"],
                "diff": l[f"{metric}_mean"] - a[f"{metric}_mean"], "welch_t": t, "welch_df": df, "p_seeds": p,
            }
            if metric == "roc_auc":
                auc_l, lo_l, hi_l = test_auc_ci(thresh, cfg, task)
                auc_a, lo_a, hi_a = test_auc_ci(thresh, "A_all_seen", task)
                entry.update({"test_auc_loto": auc_l, "test_ci_loto": f"{lo_l:.3f}-{hi_l:.3f}",
                              "test_auc_ref": auc_a, "test_ci_ref": f"{lo_a:.3f}-{hi_a:.3f}"})
            rows.append(entry)

    # Word math rescue AUC vs chance (0.5)
    for cfg in CONFIGS:
        r = rob.loc[(cfg, "word math")]
        t = (r.roc_auc_mean - 0.5) / (r.roc_auc_std / np.sqrt(N_SEEDS))
        p = 2 * stats.t.sf(abs(t), N_SEEDS - 1)
        auc, lo, hi = test_auc_ci(thresh, cfg, "word math")
        rows.append({
            "comparison": f"{cfg} vs chance", "eval_group": "word math", "metric": "roc_auc",
            "loto_mean": r.roc_auc_mean, "loto_std": r.roc_auc_std, "ref_mean": 0.5, "ref_std": 0.0,
            "diff": r.roc_auc_mean - 0.5, "welch_t": float(t), "welch_df": N_SEEDS - 1, "p_seeds": float(p),
            "test_auc_loto": auc, "test_ci_loto": f"{lo:.3f}-{hi:.3f}",
        })

    out = pd.DataFrame(rows)
    out.to_csv(res / "significance_tests.csv", index=False)
    print(out[["comparison", "eval_group", "metric", "diff", "p_seeds", "test_ci_loto", "test_ci_ref"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
