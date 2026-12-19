"""
Reproducible Scaling-Law, Phase-Transition Crossing (N_crit), and Welch t-Test Analysis
Computes exact power-law fits (Gen 5 F1 & PPL vs. Qwen2.5 parameter count),
uncertainty intervals for N_crit via calibration-CI propagation and seed-level bootstrap,
and Welch two-sample t-tests across 0.5B -> 1.5B -> 3B -> 7B.
"""

import json
import os
import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCALES = [
    (0.5e9, "0.5B", os.path.join(PROJECT_ROOT, "results_hybrid", "results_qwen2_5_0_5b_instruct")),
    (1.5e9, "1.5B", os.path.join(PROJECT_ROOT, "results_1_5b")),
    (3.0e9, "3B", os.path.join(PROJECT_ROOT, "results_hybrid", "results_qwen2_5_3b_instruct")),
    (7.0e9, "7B", os.path.join(PROJECT_ROOT, "results_7b")),
]


def fit_power_law(x: np.ndarray, y: np.ndarray):
    lx, ly = np.log(x), np.log(y)
    slope, intercept = np.polyfit(lx, ly, 1)
    ss_res = np.sum((ly - (slope * lx + intercept)) ** 2)
    ss_tot = np.sum((ly - np.mean(ly)) ** 2)
    r2 = 1.0 - ss_res / ss_tot
    return float(slope), float(np.exp(intercept)), float(r2), float(2.0 ** slope)


def main():
    N_b, f1_bic, ppl_bic, delta_auroc = [], [], [], []
    raw_f1_by_scale, lift_f1_by_scale, len_by_scale = {}, {}, {}
    calibs = {}

    for n_params, lbl, d in SCALES:
        df = pd.read_csv(os.path.join(d, "rigorous_500vault_multiseed_results_7b.csv"))
        with open(os.path.join(d, "auditor_calibration_metrics_7b.json"), "r", encoding="utf-8") as f:
            cal = json.load(f)
        calibs[lbl] = cal

        b = df[(df["arm"] == "True_Bicameral_LM") & (df["generation"] == 5)].sort_values("seed")
        u = df[(df["arm"] == "Baseline_Unconstrained") & (df["generation"] == 5)].sort_values("seed")

        raw_f1 = b["vault_f1"].to_numpy()
        lift_f1 = raw_f1 - u["vault_f1"].to_numpy()
        raw_f1_by_scale[lbl] = raw_f1
        lift_f1_by_scale[lbl] = lift_f1
        len_by_scale[lbl] = b["mean_length"].to_numpy()

        N_b.append(n_params / 1e9)
        f1_bic.append(float(raw_f1.mean()))
        ppl_bic.append(float(b["vault_perplexity"].mean()))
        delta_auroc.append(float(cal["val_auroc"] - cal["length_only_auroc_inverted_brevity"]))

    N_b = np.array(N_b)
    f1_bic = np.array(f1_bic)
    ppl_bic = np.array(ppl_bic)
    delta_auroc = np.array(delta_auroc)

    alpha_f1, c_f1, r2_f1, dbl_f1 = fit_power_law(N_b, f1_bic)
    alpha_ppl, c_ppl, r2_ppl, dbl_ppl = fit_power_law(N_b, ppl_bic)

    # 1) Monte Carlo propagation on Delta_AUROC(0.5B) -> Delta_AUROC(1.5B) = 0 crossing
    rng = np.random.default_rng(42)
    mu05 = delta_auroc[0]
    sd05 = (calibs["0.5B"]["val_auroc_95ci"][1] - calibs["0.5B"]["val_auroc_95ci"][0]) / (2.0 * 1.96)
    mu15 = delta_auroc[1]
    sd15 = (calibs["1.5B"]["val_auroc_95ci"][1] - calibs["1.5B"]["val_auroc_95ci"][0]) / (2.0 * 1.96)

    cross_auroc = []
    for _ in range(20000):
        d0 = rng.normal(mu05, sd05)
        d1 = rng.normal(mu15, sd15)
        if d0 < 0.0 < d1:
            t = (0.0 - d0) / (d1 - d0)
            cross_auroc.append(np.exp(np.log(0.5) + t * (np.log(1.5) - np.log(0.5))))
    cross_auroc = np.array(cross_auroc)
    lo_a, med_a, hi_a = np.percentile(cross_auroc, [16, 50, 84])

    # 2) Seed-level bootstrap for Gen 5 F1-lift (+0.025 separation) crossing between 0.5B and 1.5B
    cross_lift = []
    for _ in range(20000):
        l0 = rng.choice(lift_f1_by_scale["0.5B"], size=3, replace=True).mean()
        l1 = rng.choice(lift_f1_by_scale["1.5B"], size=3, replace=True).mean()
        if l0 < 0.025 < l1:
            t = (0.025 - l0) / (l1 - l0)
            cross_lift.append(np.exp(np.log(0.5) + t * (np.log(1.5) - np.log(0.5))))
    cross_lift = np.array(cross_lift)
    lo_l, med_l, hi_l = np.percentile(cross_lift, [16, 50, 84])

    print("=== POWER-LAW FITS (Qwen2.5 0.5B -> 7B, Gen 5 True_Bicameral_LM) ===")
    print(f"F1(N)  = {c_f1:.4f} * (N/1B)^({alpha_f1:+.4f}), R^2 = {r2_f1:.4f}, per-2x = x{dbl_f1:.3f}")
    print(f"PPL(N) = {c_ppl:.2f} * (N/1B)^({alpha_ppl:+.4f}), R^2 = {r2_ppl:.4f}, per-2x = x{dbl_ppl:.3f}")

    print("\n=== THRESHOLD N_crit ESTIMATES ===")
    print(f"Delta_AUROC = 0 crossing:        {med_a:.2f}B +/- {0.5*(hi_a-lo_a):.2f}B (1-sigma [{lo_a:.2f}B, {hi_a:.2f}B])")
    print(f"F1-lift = +0.025 crossing:       {med_l:.2f}B +/- {0.5*(hi_l-lo_l):.2f}B (1-sigma [{lo_l:.2f}B, {hi_l:.2f}B])")

    print("\n=== WELCH TWO-SAMPLE T-TESTS (vs. 0.5B) ===")
    for lbl in ["1.5B", "3B", "7B"]:
        t_lift, p_lift = stats.ttest_ind(lift_f1_by_scale["0.5B"], lift_f1_by_scale[lbl], equal_var=False)
        t_raw, p_raw = stats.ttest_ind(raw_f1_by_scale["0.5B"], raw_f1_by_scale[lbl], equal_var=False)
        print(f"0.5B vs {lbl}: F1-lift Welch p={p_lift:.4f} (t={t_lift:.3f}) | Raw F1 Welch p={p_raw:.4f} (t={t_raw:.3f})")

    pooled_lens = np.concatenate([len_by_scale["1.5B"], len_by_scale["3B"], len_by_scale["7B"]])
    t_len, p_len = stats.ttest_ind(len_by_scale["0.5B"], pooled_lens, equal_var=False)
    print(f"MeanLen 0.5B ({len_by_scale['0.5B'].mean():.2f}w) vs pooled >=1.5B ({pooled_lens.mean():.2f}w): Welch p={p_len:.4f} (t={t_len:.3f})")


if __name__ == "__main__":
    main()
