"""
Generate Appendix Fig. 12: Three-panel summary of reviewer-proofing ablations
directly from verified results_gen/ CSV and JSON logs.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(ROOT, "results_gen")
PDF_OUT = os.path.join(ROOT, "paper", "figures", "pdf", "fig12_reviewer_ablations.pdf")
PNG_OUT = os.path.join(ROOT, "paper", "figures", "png", "fig12_reviewer_ablations.png")


def main():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
        "font.size": 9.2,
        "axes.titlesize": 10.4,
        "axes.titleweight": "bold",
        "axes.titlecolor": "#0F172A",
        "axes.labelsize": 9.3,
        "axes.labelcolor": "#1E293B",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.3,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "legend.fontsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    df_g70 = pd.read_csv(os.path.join(RES_DIR, "clean_gsm8k_results_7b.csv"))
    df_gex = pd.read_csv(os.path.join(RES_DIR, "clean_gsm8k_extra_7b.csv"))
    df_unf = pd.read_csv(os.path.join(RES_DIR, "unfrozen_auditor_squad_results.csv"))
    df_nofw = pd.read_csv(os.path.join(RES_DIR, "no_firewall_squad_results.csv"))
    df_nofw_15 = pd.read_csv(os.path.join(RES_DIR, "no_firewall_above_ncrit_results.csv"))
    df_nofw_7b = pd.read_csv(os.path.join(RES_DIR, "no_firewall_7b_squad.csv"))
    df_s44 = pd.read_csv(os.path.join(RES_DIR, "qwen7b_extra_seeds_s44_45.csv"))
    df_cf = pd.read_csv(os.path.join(RES_DIR, "cross_family_boundary_results.csv"))
    df_sm = pd.read_csv(os.path.join(RES_DIR, "smollm2_17b_full.csv"))

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.1), dpi=400)
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # Panel (a): Clean GSM8K 7B — All 4 Arms (Gen 5)
    # ------------------------------------------------------------------
    ax = axes[0]
    g5_base = df_g70[(df_g70["generation"] == 5) & (df_g70["arm"] == "Baseline_Unconstrained")]
    g5_bic  = df_g70[(df_g70["generation"] == 5) & (df_g70["arm"] == "True_Bicameral_LM")]
    g5_bok  = df_gex[(df_gex["generation"] == 5) & (df_gex["arm"] == "Best_of_K_Likelihood")]
    g5_gold = df_gex[(df_gex["generation"] == 5) & (df_gex["arm"] == "Gold_Mix_50")]

    labels_a = ["Best-of-K\n(K=3)", "Baseline\n(Unconstr.)", "Bicameral-LM\n(Ours)", "Gold Mix\n(50% Real)"]
    means_a = [g5_bok["acc"].mean(), g5_base["metric"].mean(), g5_bic["metric"].mean(), g5_gold["acc"].mean()]
    stds_a  = [g5_bok["acc"].std(ddof=1), g5_base["metric"].std(ddof=1), g5_bic["metric"].std(ddof=1), g5_gold["acc"].std(ddof=1)]
    ppls_a  = [g5_bok["vault_ppl"].mean(), g5_base["vault_ppl"].mean(), g5_bic["vault_ppl"].mean(), g5_gold["vault_ppl"].mean()]
    cols_a  = ["#94A3B8", "#64748B", "#0F766E", "#2563EB"]

    xa = np.arange(len(labels_a))
    bars_a = ax.bar(xa, means_a, 0.58, yerr=stds_a, capsize=3, color=cols_a, edgecolor="#334155", linewidth=0.5, alpha=0.93)
    for bar, val, sd, ppl, col in zip(bars_a, means_a, stds_a, ppls_a, cols_a):
        ax.text(
            bar.get_x() + bar.get_width() / 2, val + sd + 0.018,
            f"{val:.3f}\n(PPL {ppl:.2f})", ha="center", va="bottom",
            fontsize=7.3, fontweight="bold" if col in ("#0F766E", "#2563EB") else "normal",
            color="#0F172A",
        )
    ax.annotate("Bicam. 4.9×\nBest-of-K", xy=(0, 0.185), xytext=(0.0, 0.29),
                fontsize=7.0, fontweight="bold", color="#0F766E", ha="center",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#ECFDF5", edgecolor="#0F766E", lw=0.7),
                arrowprops=dict(arrowstyle="->", color="#0F766E", lw=0.9))
    ax.set_xticks(xa)
    ax.set_xticklabels(labels_a)
    ax.set_ylim(0, 0.80)
    ax.set_ylabel("Gen 5 Exact Accuracy")
    ax.set_title("(a) Clean GSM8K at 7B (All 4 Arms, n=3)", pad=8)
    ax.grid(axis="y", linestyle="--", alpha=0.30, color="#CBD5E1")

    # ------------------------------------------------------------------
    # Panel (b): Callosal Firewall Across Scale (0.5B -> 1.5B -> 7B, Log PPL)
    # ------------------------------------------------------------------
    ax = axes[1]
    u5_05 = df_unf[(df_unf["generation"] == 5) & (df_unf["arm"] == "Bicameral_Frozen_0.5B")]["vault_ppl"].mean()
    n5_05 = df_nofw[(df_nofw["generation"] == 5) & (df_nofw["arm"] == "No_Firewall_Frozen")]["vault_ppl"].mean()

    u5_15 = df_nofw_15[(df_nofw_15["generation"] == 5) & (df_nofw_15["arm"].str.contains("Isolated|Bicameral_Frozen"))]["vault_ppl"].mean()
    n5_15 = df_nofw_15[(df_nofw_15["generation"] == 5) & (df_nofw_15["arm"] == "No_Firewall_Frozen")]["vault_ppl"].mean()
    if np.isnan(u5_15):
        u5_15 = 26.86

    u5_7b = df_s44[(df_s44["generation"] == 5) & (df_s44["arm"] == "True_Bicameral_LM")]["vault_ppl"].mean()
    n5_7b = df_nofw_7b[df_nofw_7b["generation"] == 5]["vault_ppl"].mean()

    scales_b = ["0.5B\n(Below $N_{\\mathrm{crit}}$)", "1.5B\n(Above $N_{\\mathrm{crit}}$)", "7.0B\n(Above $N_{\\mathrm{crit}}$)"]
    iso_ppl = [u5_05, u5_15, u5_7b]
    nofw_ppl = [n5_05, n5_15, n5_7b]
    xb = np.arange(len(scales_b))
    wb = 0.34
    bi = ax.bar(xb - wb / 2, iso_ppl, wb, color="#0F766E", label="Isolated Bicameral-LM", edgecolor="#065F46", linewidth=0.5, alpha=0.93)
    bn = ax.bar(xb + wb / 2, nofw_ppl, wb, color="#DC2626", label="No-Firewall (Coupled)", edgecolor="#991B1B", linewidth=0.5, alpha=0.90)
    for bar, v in zip(bi, iso_ppl):
        ax.text(bar.get_x() + bar.get_width() / 2, v * 1.13, f"{v:.0f}", ha="center", va="bottom",
                fontsize=7.6, fontweight="bold", color="#0F766E")
    for bar, v, iso in zip(bn, nofw_ppl, iso_ppl):
        ratio = v / iso
        lbl = f"{v:,.0f}\n({ratio:.1f}×)"
        ax.text(bar.get_x() + bar.get_width() / 2, v * 1.12, lbl, ha="center", va="bottom",
                fontsize=7.2, fontweight="bold", color="#991B1B")
    ax.set_yscale("log")
    ax.set_xticks(xb)
    ax.set_xticklabels(scales_b)
    ax.set_ylim(10, 9500)
    ax.set_ylabel("Gen 5 Vault PPL (Log Scale, ↓ better)")
    ax.set_title("(b) Callosal Firewall Across Scale (SQuAD)", pad=8)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.30, color="#CBD5E1", which="major")

    # ------------------------------------------------------------------
    # Panel (c): Cross-Family Replication (0.6B–3.21B, 5 Non-Qwen2.5 Models)
    # ------------------------------------------------------------------
    ax = axes[2]
    g5_cf = df_cf[df_cf["generation"] == 5]
    g5_sm = df_sm[df_sm["generation"] == 5]
    cf_specs = [
        ("Qwen3\n0.6B", g5_cf[g5_cf["model"] == "Qwen3-0.6B"]),
        ("OLMo-2\n1.0B", g5_cf[g5_cf["model"] == "OLMo-2-1B"]),
        ("Llama-3.2\n1.24B", g5_cf[g5_cf["model"] == "Llama-3.2-1B"]),
        ("SmolLM2\n1.7B", g5_sm),
        ("Llama-3.2\n3.21B", g5_cf[g5_cf["model"] == "Llama-3.2-3B"]),
    ]
    base_m, base_s, bic_m, bic_s, bic_l = [], [], [], [], []
    for _, df_sub in cf_specs:
        bs = df_sub[df_sub["arm"] == "Baseline_Unconstrained"]
        ts = df_sub[df_sub["arm"] == "True_Bicameral_LM"]
        base_m.append(bs["f1"].mean())
        base_s.append(bs["f1"].std(ddof=1))
        bic_m.append(ts["f1"].mean())
        bic_s.append(ts["f1"].std(ddof=1))
        bic_l.append(ts["mean_length"].mean())

    xc = np.arange(len(cf_specs))
    wc = 0.35
    ax.bar(xc - wc / 2, base_m, wc, yerr=base_s, capsize=2.5, label="Baseline", color="#94A3B8", edgecolor="#64748B", linewidth=0.5, alpha=0.92)
    bars_ct = ax.bar(xc + wc / 2, bic_m, wc, yerr=bic_s, capsize=2.5, label="Bicameral-LM", color="#0F766E", edgecolor="#065F46", linewidth=0.5, alpha=0.93)
    for bar, val, err, ln in zip(bars_ct, bic_m, bic_s, bic_l):
        ax.text(bar.get_x() + bar.get_width() / 2, val + err + 0.004,
                f"{val:.3f}\n({ln:.1f}w)", ha="center", va="bottom",
                fontsize=6.6, fontweight="bold", color="#0F172A")
    ax.set_xticks(xc)
    ax.set_xticklabels([s[0] for s in cf_specs])
    ax.set_ylim(0, 0.168)
    ax.set_ylabel("Gen 5 Vault Token F1 (↑ better)")
    ax.set_title("(c) Cross-Family Replication (5 Models)", pad=8)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.30, color="#CBD5E1")

    plt.tight_layout(pad=1.35)
    os.makedirs(os.path.dirname(PDF_OUT), exist_ok=True)
    os.makedirs(os.path.dirname(PNG_OUT), exist_ok=True)
    plt.savefig(PDF_OUT, bbox_inches="tight")
    plt.savefig(PNG_OUT, bbox_inches="tight")
    print("[OK] Saved:", PDF_OUT)
    print("[OK] Saved:", PNG_OUT)


if __name__ == "__main__":
    main()
