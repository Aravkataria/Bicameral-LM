"""
Renders Figure 9: Cross-Scale Phase Transition (135M -> 1.5B -> 7B)
Reads directly from verified CSV/JSON outputs in results/, results_1_5b/, and results_7b/.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PDF_OUT = os.path.join(PROJECT_ROOT, "paper", "figures", "pdf", "fig9_scaling_phase_transition.pdf")
PNG_OUT = os.path.join(PROJECT_ROOT, "paper", "figures", "images", "fig9_scaling_phase_transition.png")


def load_scale_stats():
    df_135m = pd.read_csv(os.path.join(PROJECT_ROOT, "results", "rigorous_500vault_multiseed_results.csv"))
    df_1_5b = pd.read_csv(os.path.join(PROJECT_ROOT, "results_1_5b", "rigorous_500vault_multiseed_results_7b.csv"))
    df_7b = pd.read_csv(os.path.join(PROJECT_ROOT, "results_7b", "rigorous_500vault_multiseed_results_7b.csv"))

    cal_135m = json.load(open(os.path.join(PROJECT_ROOT, "results", "auditor_calibration_metrics.json")))
    cal_1_5b = json.load(open(os.path.join(PROJECT_ROOT, "results_1_5b", "auditor_calibration_metrics_7b.json")))
    cal_7b = json.load(open(os.path.join(PROJECT_ROOT, "results_7b", "auditor_calibration_metrics_7b.json")))

    pr_135m = json.load(open(os.path.join(PROJECT_ROOT, "results", "syntactic_probe_metrics.json")))
    pr_1_5b = json.load(open(os.path.join(PROJECT_ROOT, "results_1_5b", "syntactic_probe_metrics_7b.json")))
    pr_7b = json.load(open(os.path.join(PROJECT_ROOT, "results_7b", "syntactic_probe_metrics_7b.json")))

    score_a_135m = next(x["chamber2_score"] for x in pr_135m["treaty_probe"] if x["candidate"] == "A")
    score_a_1_5b = next(x["score"] for x in pr_1_5b["probes"] if x["candidate"] == "A")
    score_a_7b = next(x["score"] for x in pr_7b["probes"] if x["candidate"] == "A")

    def gen5_stats(df, arm, metric):
        sub = df[(df["arm"] == arm) & (df["generation"] == 5)][metric]
        return float(sub.mean()), float(sub.std(ddof=1) / np.sqrt(len(sub)))

    scales = ["135M\n(SmolLM)", "1.5B\n(Qwen2.5)", "7B\n(Qwen2.5)"]
    aurocs = [cal_135m["val_auroc"], cal_1_5b["val_auroc"], cal_7b["val_auroc"]]
    score_a = [score_a_135m, score_a_1_5b, score_a_7b]

    dfs = [df_135m, df_1_5b, df_7b]
    arms = ["Baseline_Unconstrained", "True_Bicameral_LM", "Gold_Mix"]
    ppl = {arm: [gen5_stats(d, arm, "vault_perplexity") for d in dfs] for arm in arms}
    f1 = {arm: [gen5_stats(d, arm, "vault_f1") for d in dfs] for arm in arms}
    return scales, aurocs, score_a, ppl, f1


def main():
    scales, aurocs, score_a, ppl, f1 = load_scale_stats()
    x = np.arange(len(scales))

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
    })

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.85), dpi=600)
    fig.subplots_adjust(wspace=0.30, top=0.74, bottom=0.16, left=0.06, right=0.98)

    # Panel A: Auditor AUROC & Single-Token "A" Score
    ax = axes[0]
    w = 0.34
    b1 = ax.bar(x - w / 2, aurocs, width=w, color="#1f77b4", edgecolor="black", linewidth=0.6, label="Auditor AUROC")
    b2 = ax.bar(x + w / 2, score_a, width=w, color="#d62728", edgecolor="black", linewidth=0.6, label='Score on "A"')
    ax.axhline(0.55, color="#2ca02c", linestyle="--", linewidth=1.4, label=r"$\tau=0.55$")
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=8.0)
    for bar in b2:
        h = bar.get_height()
        if 0.45 <= h <= 0.56:
            ax.text(bar.get_x() + bar.get_width() / 2, h - 0.07, f"{h:.2f}", ha="center", va="top", fontsize=8.0, color="white", fontweight="bold")
        else:
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=8.0)
    ax.set_xticks(x)
    ax.set_xticklabels(scales)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Score / AUROC")
    ax.set_title("(A) Shortcut Rejection vs. Scale")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.13), ncol=3, frameon=True, framealpha=0.95, columnspacing=0.8, handletextpad=0.4)

    styles = {
        "Baseline_Unconstrained": ("Unconstrained Baseline", "#d62728", "o", "--"),
        "True_Bicameral_LM": ("True Bicameral-LM", "#2ca02c", "s", "-"),
        "Gold_Mix": ("Gold Mix (50% Human)", "#17becf", "^", "-."),
    }

    # Panel B: Gen 5 Perplexity (Log Scale)
    ax = axes[1]
    for arm, (label, col, mk, ls) in styles.items():
        means = [v[0] for v in ppl[arm]]
        sems = [v[1] for v in ppl[arm]]
        ax.errorbar(x, means, yerr=sems, label=label, color=col, marker=mk, linestyle=ls, linewidth=2.1, markersize=5.5, capsize=3)
        if arm == "True_Bicameral_LM":
            b_offsets = [(0, 16), (14, 2), (0, 10)]
            for xi, m, (ox, oy) in zip(x, means, b_offsets):
                ax.annotate(f"{m:.1f}", (xi, m), textcoords="offset points", xytext=(ox, oy), ha="center", fontsize=7.6, color="#1b6e1b", fontweight="bold")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(scales)
    ax.set_ylim(7, 3200)
    ax.set_ylabel("Gen 5 Vault Perplexity (Log)")
    ax.set_title("(B) Gen 5 Perplexity Crossover")
    ax.grid(True, which="both", linestyle=":", alpha=0.4)

    # Panel C: Gen 5 Token F1
    ax = axes[2]
    for arm, (label, col, mk, ls) in styles.items():
        means = [v[0] for v in f1[arm]]
        sems = [v[1] for v in f1[arm]]
        ax.errorbar(x, means, yerr=sems, label=label, color=col, marker=mk, linestyle=ls, linewidth=2.1, markersize=5.5, capsize=3)
        if arm == "True_Bicameral_LM":
            offsets = [(16, -2), (0, -16), (-4, -15)]
            for xi, m, (ox, oy) in zip(x, means, offsets):
                ax.annotate(f"{m:.3f}", (xi, m), textcoords="offset points", xytext=(ox, oy), ha="center", fontsize=7.6, color="#1b6e1b", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(scales)
    ax.set_ylim(-0.015, 0.24)
    ax.set_ylabel("Gen 5 SQuAD Token F1")
    ax.set_title("(C) Gen 5 Factual Accuracy")
    ax.grid(True, linestyle=":", alpha=0.45)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.68, 0.96), frameon=True, framealpha=0.95)

    os.makedirs(os.path.dirname(PDF_OUT), exist_ok=True)
    os.makedirs(os.path.dirname(PNG_OUT), exist_ok=True)
    fig.savefig(PDF_OUT, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(PNG_OUT, dpi=600, bbox_inches="tight", pad_inches=0.05)
    print("Saved:", PDF_OUT, "and", PNG_OUT)


if __name__ == "__main__":
    main()
