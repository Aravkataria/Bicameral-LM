"""
Generate Appendix Fig. 12: Three-panel summary of reviewer-proofing ablations
from results_gen/ CSV and JSON logs.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(ROOT, "results_gen")
PDF_OUT = os.path.join(ROOT, "paper", "figures", "pdf", "fig12_reviewer_ablations.pdf")
PNG_OUT = os.path.join(ROOT, "paper", "figures", "png", "fig12_reviewer_ablations.png")


def main():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    df_g05 = pd.read_csv(os.path.join(RES_DIR, "clean_gsm8k_results_05b.csv"))
    df_g70 = pd.read_csv(os.path.join(RES_DIR, "clean_gsm8k_results_7b.csv"))
    df_gsm = pd.concat([df_g05, df_g70], ignore_index=True)
    df_unf = pd.read_csv(os.path.join(RES_DIR, "unfrozen_auditor_squad_results.csv"))
    df_nofw = pd.read_csv(os.path.join(RES_DIR, "no_firewall_squad_results.csv"))
    cal_cf = json.load(open(os.path.join(RES_DIR, "cross_family_calibration.json")))

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 3.8), dpi=300)

    # ------------------------------------------------------------------
    # Panel (a): Clean GSM8K Gen 5 Accuracy & PPL (0.5B vs 7.0B)
    # ------------------------------------------------------------------
    ax = axes[0]
    arms = ["Baseline_Unconstrained", "True_Bicameral_LM"]
    arm_labels = ["Baseline\n(100% pass)", "Bicameral-LM\n(8.7% / 19.0%)"]
    x = np.arange(len(arms))
    w = 0.32

    g5 = df_gsm[df_gsm["generation"] == 5]
    m05 = [g5[(g5["scale"] == "0.5B") & (g5["arm"] == a)]["metric"].mean() for a in arms]
    s05 = [g5[(g5["scale"] == "0.5B") & (g5["arm"] == a)]["metric"].std() for a in arms]
    p05 = [g5[(g5["scale"] == "0.5B") & (g5["arm"] == a)]["vault_ppl"].mean() for a in arms]
    m70 = [g5[(g5["scale"] == "7.0B") & (g5["arm"] == a)]["metric"].mean() for a in arms]
    s70 = [g5[(g5["scale"] == "7.0B") & (g5["arm"] == a)]["metric"].std() for a in arms]
    p70 = [g5[(g5["scale"] == "7.0B") & (g5["arm"] == a)]["vault_ppl"].mean() for a in arms]

    b1 = ax.bar(x - w / 2, m05, w, yerr=s05, capsize=3, color="#6c7a89", label="Qwen2.5-0.5B", alpha=0.9)
    b2 = ax.bar(x + w / 2, m70, w, yerr=s70, capsize=3, color="#008080", label="Qwen2.5-7B", alpha=0.92)
    for bar, val, sd, ppl in zip(b1, m05, s05, p05):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 0.015, f"{val:.2f}\n({ppl:.2f})",
                ha="center", va="bottom", fontsize=7.2, color="#49545f")
    for bar, val, sd, ppl in zip(b2, m70, s70, p70):
        ax.text(bar.get_x() + bar.get_width() / 2, val + sd + 0.015, f"{val:.2f}\n({ppl:.2f})",
                ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#005757")
    ax.set_xticks(x)
    ax.set_xticklabels(arm_labels)
    ax.set_ylim(0, 0.64)
    ax.set_ylabel("Gen 5 Exact Acc (PPL)")
    ax.set_title("(a) Clean GSM8K (0.5B vs. 7B)")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", linestyle=":", alpha=0.4)

    # ------------------------------------------------------------------
    # Panel (b): Firewall & Re-Calibration Ablation (0.5B SQuAD Gen 5)
    # ------------------------------------------------------------------
    ax = axes[1]
    u5 = df_unf[df_unf["generation"] == 5]
    n5 = df_nofw[df_nofw["generation"] == 5]

    labels_b = ["Bicameral\nFrozen", "Bicameral\nRe-Calib.", "No-Firewall\nFrozen", "No-Firewall\nRe-Calib."]
    f1_means = [
        u5[u5["arm"] == "Bicameral_Frozen_0.5B"]["metric"].mean(),
        u5[u5["arm"] == "Bicameral_Recalibrated_0.5B"]["metric"].mean(),
        n5[n5["arm"] == "No_Firewall_Frozen"]["f1"].mean(),
        n5[n5["arm"] == "No_Firewall_Recalibrated"]["f1"].mean(),
    ]
    f1_stds = [
        u5[u5["arm"] == "Bicameral_Frozen_0.5B"]["metric"].std(),
        u5[u5["arm"] == "Bicameral_Recalibrated_0.5B"]["metric"].std(),
        n5[n5["arm"] == "No_Firewall_Frozen"]["f1"].std(),
        n5[n5["arm"] == "No_Firewall_Recalibrated"]["f1"].std(),
    ]
    ppls = [
        u5[u5["arm"] == "Bicameral_Frozen_0.5B"]["vault_ppl"].mean(),
        u5[u5["arm"] == "Bicameral_Recalibrated_0.5B"]["vault_ppl"].mean(),
        n5[n5["arm"] == "No_Firewall_Frozen"]["vault_ppl"].mean(),
        n5[n5["arm"] == "No_Firewall_Recalibrated"]["vault_ppl"].mean(),
    ]
    colors_b = ["#2b8cbe", "#008080", "#d95f02", "#b2182b"]
    xb = np.arange(len(labels_b))
    bars_b = ax.bar(xb, f1_means, 0.56, yerr=f1_stds, capsize=3, color=colors_b, alpha=0.9)
    for bar, f1_v, f1_s, ppl_v in zip(bars_b, f1_means, f1_stds, ppls):
        ax.text(bar.get_x() + bar.get_width() / 2, f1_v + f1_s + 0.003, f"{f1_v:.3f}\n(PPL {ppl_v:.0f})",
                ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b)
    ax.set_ylim(0, 0.068)
    ax.set_ylabel("Gen 5 Vault Token F1")
    ax.set_title("(b) Callosal Firewall & Re-Calibration (0.5B)")
    ax.grid(axis="y", linestyle=":", alpha=0.4)

    # ------------------------------------------------------------------
    # Panel (c): Cross-Family Boundary & 3B Flip (SQuAD Gen 5 F1 & Len)
    # ------------------------------------------------------------------
    ax = axes[2]
    df_cf = pd.read_csv(os.path.join(RES_DIR, "cross_family_boundary_results.csv"))
    g5_cf = df_cf[df_cf["generation"] == 5]
    cf_models = [
        ("Qwen3-0.6B", "Qwen3\n0.6B"),
        ("OLMo-2-1B", "OLMo-2\n1.0B"),
        ("Llama-3.2-1B", "Llama-3.2\n1.24B"),
        ("Llama-3.2-3B", "Llama-3.2\n3.21B"),
    ]
    base_means, base_stds, bic_means, bic_stds, bic_lens = [], [], [], [], []
    for m_key, _ in cf_models:
        b_sub = g5_cf[(g5_cf["model"] == m_key) & (g5_cf["arm"] == "Baseline_Unconstrained")]
        t_sub = g5_cf[(g5_cf["model"] == m_key) & (g5_cf["arm"] == "True_Bicameral_LM")]
        base_means.append(b_sub["f1"].mean())
        base_stds.append(b_sub["f1"].std())
        bic_means.append(t_sub["f1"].mean())
        bic_stds.append(t_sub["f1"].std())
        bic_lens.append(t_sub["mean_length"].mean())

    xc = np.arange(len(cf_models))
    w_c = 0.34
    bars_cb = ax.bar(xc - w_c / 2, base_means, w_c, yerr=base_stds, capsize=3,
                     label="Baseline", color="#9aa5b1", alpha=0.9)
    bars_ct = ax.bar(xc + w_c / 2, bic_means, w_c, yerr=bic_stds, capsize=3,
                     label="Bicameral-LM", color="#008080", alpha=0.9)
    for bar, val, err, ln in zip(bars_ct, bic_means, bic_stds, bic_lens):
        ax.text(bar.get_x() + bar.get_width() / 2, val + err + 0.004,
                f"{val:.3f}\n({ln:.1f}w)", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl in cf_models])
    ax.set_ylim(0, 0.165)
    ax.set_ylabel("Gen 5 Vault Token F1")
    ax.set_title("(c) Cross-Family Check (0.6B–3.21B)")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", linestyle=":", alpha=0.4)

    plt.tight_layout(pad=1.2)
    os.makedirs(os.path.dirname(PDF_OUT), exist_ok=True)
    os.makedirs(os.path.dirname(PNG_OUT), exist_ok=True)
    plt.savefig(PDF_OUT, bbox_inches="tight")
    plt.savefig(PNG_OUT, bbox_inches="tight")
    print("[OK] Saved:", PDF_OUT)
    print("[OK] Saved:", PNG_OUT)


if __name__ == "__main__":
    main()
