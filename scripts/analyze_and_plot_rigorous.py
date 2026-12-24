"""
================================================================================
Bicameral-LM: Multi-Seed Statistical Analysis & Camera-Ready Publication Suite
================================================================================
Responsibilities:
  1. Strictly evaluates the 5-seed, 7-arm empirical dataset (rigorous_500vault_multiseed_results.csv).
  2. Computes hierarchical seed-level paired hypothesis tests (N=5 independent seeds):
     - Avoids naive flat-pooling (2500 items).
     - Reports paired t-test, Wilcoxon signed-rank, Cohen's d, and 95% CIs across seeds.
  3. Outputs camera-ready LaTeX table (results/main_results_table.tex).
  4. Generates standardized publication figures (PDF + 300 DPI PNG) with clear labeling.
================================================================================
"""

import os
import sys
import glob
import json
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
try:
    import seaborn as sns
except ImportError:
    sns = None

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
FIGURES_IMG_DIR = os.path.join(PROJECT_ROOT, "paper", "figures", "images")
FIGURES_PDF_DIR = os.path.join(PROJECT_ROOT, "paper", "figures", "pdf")
os.makedirs(FIGURES_IMG_DIR, exist_ok=True)
os.makedirs(FIGURES_PDF_DIR, exist_ok=True)

CSV_PATH = os.path.join(RESULTS_DIR, "rigorous_500vault_multiseed_results.csv")
STATS_OUTPUT = os.path.join(RESULTS_DIR, "paired_seed_level_statistics.json")
LATEX_TABLE_OUTPUT = os.path.join(RESULTS_DIR, "main_results_table.tex")

# Set publication style
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.titlesize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 9.5,
    "figure.titlesize": 15,
    "lines.linewidth": 2.4,
    "lines.markersize": 7.5,
    "grid.alpha": 0.4,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

SUPPORTED_ARMS = [
    "Baseline_Unconstrained",
    "Random_Drop",
    "Length_Control",
    "Best_of_K_Likelihood",
    "True_Bicameral_LM",
    "Oracle_Filter",
    "Gold_Mix"
]

COLORS = {
    "Baseline_Unconstrained": "#DC2626",   # Crimson Red
    "Random_Drop":            "#4B5563",   # Slate Gray
    "Length_Control":         "#D97706",   # Amber Orange
    "Best_of_K_Likelihood":   "#7C3AED",   # Purple
    "True_Bicameral_LM":      "#0F766E",   # Deep Teal (Primary Method)
    "Oracle_Filter":          "#92400E",   # Warm Brown
    "Gold_Mix":               "#2563EB",   # Royal Blue
}

MARKER_SYMBOLS = {
    "Baseline_Unconstrained": "o",
    "Random_Drop":            "D",
    "Length_Control":         "v",
    "Best_of_K_Likelihood":   "^",
    "True_Bicameral_LM":      "s",
    "Oracle_Filter":          "P",
    "Gold_Mix":               "*",
}

LINE_STYLES = {
    "Baseline_Unconstrained": "--",
    "Random_Drop":            ":",
    "Length_Control":         "-.",
    "Best_of_K_Likelihood":   "-.",
    "True_Bicameral_LM":      "-",
    "Oracle_Filter":          ":",
    "Gold_Mix":               "-",
}

LABELS = {
    "Baseline_Unconstrained": "Unconstrained Baseline",
    "Random_Drop":            r"Random Drop (Volume Matched $N=25$)",
    "Length_Control":         r"Length Control ($\leq 6$ words)",
    "Best_of_K_Likelihood":   r"Best-of-K Likelihood ($K=3$)",
    "True_Bicameral_LM":      r"Bicameral-LM (Fixed Quota $N=25$)",
    "Oracle_Filter":          r"Oracle Filter (Best F1 $> 0.0$)",
    "Gold_Mix":               "Gold Mix (50% Ground Truth)",
}


def compute_hierarchical_seed_statistics(df: pd.DataFrame):
    """
    Computes rigorous hierarchical seed-level paired hypothesis tests (N=5 independent seeds).
    Avoids flat-pooling 2,500 items, addressing reviewer concern on cluster independence.
    """
    print("=" * 80)
    print("COMPUTING HIERARCHICAL SEED-LEVEL STATISTICS (N=5 INDEPENDENT SEEDS)")
    print("=" * 80)

    g5 = df[df["generation"] == 5]
    seeds = sorted(g5["seed"].unique())
    n_seeds = len(seeds)
    print(f"Independent random seeds analyzed ({n_seeds}): {seeds}")

    base_sub = g5[g5["arm"] == "Baseline_Unconstrained"].set_index("seed")
    stat_summary = {"n_seeds": n_seeds, "seeds": [int(s) for s in seeds], "comparisons_vs_baseline": {}}

    for arm in SUPPORTED_ARMS:
        if arm == "Baseline_Unconstrained":
            continue
        arm_sub = g5[g5["arm"] == arm].set_index("seed")
        common_seeds = sorted(list(set(arm_sub.index).intersection(set(base_sub.index))))
        if len(common_seeds) < 3:
            continue

        arm_metrics = {}
        for metric in ["vault_perplexity", "vault_f1", "vault_em", "distinct_1"]:
            x_arm = arm_sub.loc[common_seeds, metric].to_numpy()
            x_base = base_sub.loc[common_seeds, metric].to_numpy()
            diffs = x_arm - x_base

            mean_diff = float(np.mean(diffs))
            std_diff = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
            sem_diff = std_diff / np.sqrt(len(diffs)) if len(diffs) > 1 else 0.0

            # Paired Student's t-test
            if std_diff > 1e-12:
                t_stat, p_val_two = stats.ttest_rel(x_arm, x_base)
                cohen_d = float(mean_diff / std_diff)
                t_crit = stats.t.ppf(0.975, df=len(diffs) - 1)
                ci_95 = [float(mean_diff - t_crit * sem_diff), float(mean_diff + t_crit * sem_diff)]
            else:
                t_stat, p_val_two, cohen_d = 0.0, 1.0, 0.0
                ci_95 = [float(mean_diff), float(mean_diff)]

            # Wilcoxon signed rank test
            try:
                w_res = stats.wilcoxon(x_arm, x_base)
                w_pval = float(w_res.pvalue)
            except Exception:
                w_pval = 1.0

            arm_metrics[metric] = {
                "mean_arm": float(np.mean(x_arm)),
                "std_arm": float(np.std(x_arm, ddof=1)),
                "mean_baseline": float(np.mean(x_base)),
                "std_baseline": float(np.std(x_base, ddof=1)),
                "mean_diff": round(mean_diff, 4),
                "std_diff": round(std_diff, 4),
                "ci_95": [round(ci_95[0], 4), round(ci_95[1], 4)],
                "cohen_d": round(cohen_d, 3),
                "t_statistic": round(float(t_stat), 3),
                "p_value_t": round(float(p_val_two), 4),
                "p_value_wilcoxon": round(w_pval, 4)
            }

        stat_summary["comparisons_vs_baseline"][arm] = arm_metrics
        print(f"\n[{arm} vs. Baseline]")
        print(f"  PPL: {arm_metrics['vault_perplexity']['mean_arm']:.2f} vs {arm_metrics['vault_perplexity']['mean_baseline']:.2f} (diff = {arm_metrics['vault_perplexity']['mean_diff']:.2f}, p = {arm_metrics['vault_perplexity']['p_value_t']:.4f})")
        print(f"  F1:  {arm_metrics['vault_f1']['mean_arm']:.4f} vs {arm_metrics['vault_f1']['mean_baseline']:.4f} (diff = {arm_metrics['vault_f1']['mean_diff']:.4f}, p = {arm_metrics['vault_f1']['p_value_t']:.4f})")
        print(f"  D1:  {arm_metrics['distinct_1']['mean_arm']:.4f} vs {arm_metrics['distinct_1']['mean_baseline']:.4f} (diff = {arm_metrics['distinct_1']['mean_diff']:.4f})")

    with open(STATS_OUTPUT, "w", encoding="utf-8") as f:
        json.dump(stat_summary, f, indent=2)
    print(f"\n[Statistics] Saved hierarchical seed-level statistics to: {STATS_OUTPUT}")
    return stat_summary


def safe_savefig(fig, filepath):
    """Saves figure safely on Windows, avoiding file lock collisions."""
    norm_path = os.path.normpath(filepath).replace("\\", "/")
    os.makedirs(os.path.dirname(norm_path), exist_ok=True)
    try:
        fig.savefig(norm_path, bbox_inches="tight", pad_inches=0.30, dpi=300)
    except OSError:
        base, ext = os.path.splitext(norm_path)
        alt_path = f"{base}_updated{ext}"
        fig.savefig(alt_path, bbox_inches="tight", pad_inches=0.30, dpi=300)


def get_stats(sub: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Computes mean, sample standard deviation, and SEM across independent seeds."""
    grouped = sub.groupby("generation")[metric]
    mean = grouped.mean()
    std = grouped.std().fillna(0.0)
    count = grouped.count()
    sem = std / np.sqrt(count)
    return pd.DataFrame({
        "generation": mean.index,
        "mean": mean.values,
        "std": std.values,
        "sem": sem.values,
    })


def generate_latex_table(df: pd.DataFrame):
    """Generates camera-ready LaTeX table for all 7 arms across generations 0 to 5."""
    lines = [
        r"% Camera-ready table generated from 5-seed, 7-arm empirical benchmark (210 total runs)",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Empirical evaluation across 5 recursive self-training generations on the cryptographically sealed 500-item Vault test set ($N=5$ independent seeds: 41, 42, 43, 44, 45). Metrics report sample mean $\pm$ standard deviation across seeds.}",
        r"\label{tab:main_results}",
        r"\small",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"\textbf{Experimental Arm} & \textbf{Gen} & \textbf{Vault PPL} $\downarrow$ & \textbf{Token F1} $\uparrow$ & \textbf{Exact Match} $\uparrow$ & \textbf{Distinct-1} $\uparrow$ & \textbf{Pass Rate (\%)} \\",
        r"\midrule"
    ]

    for arm in SUPPORTED_ARMS:
        arm_rows = df[df["arm"] == arm]
        if arm_rows.empty:
            continue
        label = LABELS.get(arm, arm).replace("%", r"\%")
        lines.append(rf"\multicolumn{{7}}{{l}}{{\textbf{{{label}}}}} \\")
        for g in range(6):
            g_rows = arm_rows[arm_rows["generation"] == g]
            if g_rows.empty:
                continue
            ppl_m = g_rows["vault_perplexity"].mean()
            ppl_s = g_rows["vault_perplexity"].std()
            f1_m = g_rows["vault_f1"].mean()
            f1_s = g_rows["vault_f1"].std()
            em_m = g_rows["vault_em"].mean()
            em_s = g_rows["vault_em"].std()
            d1_m = g_rows["distinct_1"].mean()
            pass_m = g_rows["pass_rate"].mean() * 100.0

            ppl_str = f"{ppl_m:.2f}" if pd.isna(ppl_s) or ppl_s == 0 else f"{ppl_m:.2f} $\\pm$ {ppl_s:.2f}"
            f1_str = f"{f1_m:.4f}" if pd.isna(f1_s) or f1_s == 0 else f"{f1_m:.4f} $\\pm$ {f1_s:.4f}"
            em_str = f"{em_m:.4f}" if pd.isna(em_s) or em_s == 0 else f"{em_m:.4f} $\\pm$ {em_s:.4f}"
            d1_str = f"{d1_m:.4f}"
            pass_str = f"{pass_m:.1f}\\%"

            lines.append(rf" & {g} & {ppl_str} & {f1_str} & {em_str} & {d1_str} & {pass_str} \\")
        lines.append(r"\midrule")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")

    latex_content = "\n".join(lines)
    with open(LATEX_TABLE_OUTPUT, "w", encoding="utf-8") as f:
        f.write(latex_content)
    print(f"[LaTeX] Generated publication table at: {LATEX_TABLE_OUTPUT}")


def plot_master_4panel(df: pd.DataFrame):
    """
    Master 2x2 Publication Benchmark:
      (A) Factual Precision (Token F1)
      (B) Vault Perplexity (Log Scale)
      (C) Lexical Diversity (Distinct-1)
      (D) Auditor Pass Rate Trajectory
    Features a clean, unified top legend bar (ncol=4) ensuring ZERO overlapping boxes.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2), dpi=300)

    # ----------------- Subplot (0, 0): Factual Precision -----------------
    ax0 = axes[0, 0]
    for arm in SUPPORTED_ARMS:
        sub = df[df["arm"] == arm]
        if sub.empty:
            continue
        c, sym, ls, label = COLORS[arm], MARKER_SYMBOLS[arm], LINE_STYLES[arm], LABELS[arm]
        agg = get_stats(sub, "vault_f1")
        ax0.plot(agg["generation"], agg["mean"], linestyle=ls, marker=sym, color=c, label=label,
                 linewidth=2.4, markersize=7.5, markeredgecolor="white", markeredgewidth=0.8)
        if (agg["sem"] > 0).any():
            ax0.fill_between(agg["generation"], agg["mean"] - agg["sem"], agg["mean"] + agg["sem"], color=c, alpha=0.16)

    ax0.set_title("(A) Factual Precision Under Recursive Self-Training", fontweight="bold", pad=10)
    ax0.set_xlabel("Recursive Generation ($g$)", fontweight="bold")
    ax0.set_ylabel("Stanford SQuAD Token F1", fontweight="bold")
    ax0.set_xticks(range(0, 6))
    ax0.grid(True, linestyle="--", alpha=0.35)

    # ----------------- Subplot (0, 1): Vault Perplexity -----------------
    ax1 = axes[0, 1]
    for arm in SUPPORTED_ARMS:
        sub = df[df["arm"] == arm]
        if sub.empty:
            continue
        c, sym, ls, label = COLORS[arm], MARKER_SYMBOLS[arm], LINE_STYLES[arm], LABELS[arm]
        agg = get_stats(sub, "vault_perplexity")
        ax1.plot(agg["generation"], agg["mean"], linestyle=ls, marker=sym, color=c, label=label,
                 linewidth=2.4, markersize=7.5, markeredgecolor="white", markeredgewidth=0.8)
        if (agg["sem"] > 0).any():
            ax1.fill_between(agg["generation"], agg["mean"] - agg["sem"], agg["mean"] + agg["sem"], color=c, alpha=0.16)

    ax1.set_title("(B) Held-Out Vault Perplexity Dynamics", fontweight="bold", pad=10)
    ax1.set_xlabel("Recursive Generation ($g$)", fontweight="bold")
    ax1.set_ylabel("Perplexity (Log Scale)", fontweight="bold")
    ax1.set_yscale("log")
    ax1.set_xticks(range(0, 6))
    ax1.set_ylim(35, 5000)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.yaxis.grid(True, linestyle="--", alpha=0.25, which="both")
    ax1.xaxis.grid(False)

    # ----------------- Subplot (1, 0): Vocabulary Diversity -----------------
    ax2 = axes[1, 0]
    for arm in SUPPORTED_ARMS:
        sub = df[df["arm"] == arm]
        if sub.empty:
            continue
        c, sym, ls, label = COLORS[arm], MARKER_SYMBOLS[arm], LINE_STYLES[arm], LABELS[arm]
        agg = get_stats(sub, "distinct_1")
        ax2.plot(agg["generation"], agg["mean"], linestyle=ls, marker=sym, color=c, label=label,
                 linewidth=2.4, markersize=7.5, markeredgecolor="white", markeredgewidth=0.8)
        if (agg["sem"] > 0).any():
            ax2.fill_between(agg["generation"], agg["mean"] - agg["sem"], agg["mean"] + agg["sem"], color=c, alpha=0.16)

    ax2.set_title("(C) Lexical Diversity (Distinct-1 Ratio)", fontweight="bold", pad=10)
    ax2.set_xlabel("Recursive Generation ($g$)", fontweight="bold")
    ax2.set_ylabel("Held-Out Distinct-1", fontweight="bold")
    ax2.set_xticks(range(0, 6))
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.yaxis.grid(True, linestyle="--", alpha=0.25)
    ax2.xaxis.grid(False)

    # ----------------- Subplot (1, 1): Acceptance / Pass Rate -----------------
    ax3 = axes[1, 1]
    for arm in SUPPORTED_ARMS:
        sub = df[df["arm"] == arm]
        if sub.empty:
            continue
        c, sym, ls, label = COLORS[arm], MARKER_SYMBOLS[arm], LINE_STYLES[arm], LABELS[arm]
        agg = get_stats(sub, "pass_rate")
        ax3.plot(agg["generation"], agg["mean"] * 100.0, linestyle=ls, marker=sym, color=c, label=label,
                 linewidth=2.4, markersize=7.5, markeredgecolor="white", markeredgewidth=0.8)
        if (agg["sem"] > 0).any():
            ax3.fill_between(agg["generation"], (agg["mean"] - agg["sem"]) * 100.0, (agg["mean"] + agg["sem"]) * 100.0, color=c, alpha=0.16)

    ax3.set_title("(D) Self-Curation Pass Rate Dynamics", fontweight="bold", pad=10)
    ax3.set_xlabel("Recursive Generation ($g$)", fontweight="bold")
    ax3.set_ylabel("Buffer Pass Rate (%)", fontweight="bold")
    ax3.set_xticks(range(0, 6))
    ax3.set_ylim(-5, 105)
    ax3.grid(True, linestyle="--", alpha=0.35)

    # Unified Global Legend placed cleanly outside the plotting area
    handles, labels = ax0.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.985),
               ncol=4, frameon=True, facecolor="#ffffff", framealpha=0.95,
               edgecolor="#b0b0b0", fontsize=9.8, handlelength=2.8, columnspacing=1.4)

    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.925])
    safe_savefig(fig, os.path.join(FIGURES_IMG_DIR, "fig1_master_multiseed_4panel.png"))
    safe_savefig(fig, os.path.join(FIGURES_PDF_DIR, "fig1_master_multiseed_4panel.pdf"))
    plt.close(fig)
    print("[Plot] Saved Master 4-Panel Benchmark: fig1_master_multiseed_4panel.png/.pdf")


def plot_master_horizontal_banner(df: pd.DataFrame):
    """
    Master 1x4 Horizontal Banner Publication Benchmark:
      (A) Factual Precision (Token F1)
      (B) Vault Perplexity (Log Scale)
      (C) Lexical Diversity (Distinct-1)
      (D) Filter Pass Rate (%)
    Designed specifically for 2-column conference spans (\\begin{figure*}) and GitHub headers.
    Features an unobstructed 1x4 layout with a unified top legend bar (ncol=7).
    """
    fig, axes = plt.subplots(1, 4, figsize=(22.0, 5.0), dpi=300)

    # (A) Factual Precision
    ax0 = axes[0]
    for arm in SUPPORTED_ARMS:
        sub = df[df["arm"] == arm]
        if sub.empty:
            continue
        c, sym, ls, label = COLORS[arm], MARKER_SYMBOLS[arm], LINE_STYLES[arm], LABELS[arm]
        agg = get_stats(sub, "vault_f1")
        ax0.plot(agg["generation"], agg["mean"], linestyle=ls, marker=sym, color=c, label=label,
                 linewidth=2.2, markersize=7.0, markeredgecolor="white", markeredgewidth=0.8)
        if (agg["sem"] > 0).any():
            ax0.fill_between(agg["generation"], agg["mean"] - agg["sem"], agg["mean"] + agg["sem"], color=c, alpha=0.16)
    ax0.axvspan(2.0, 5.0, color="#FEE2E2", alpha=0.28, zorder=0)
    ax0.annotate("Brevity Collapse\n(F1 $\\to$ 0.0002)", xy=(3.0, 0.001), xytext=(3.80, 0.023),
                 fontsize=8.2, fontweight="bold", color="#991B1B", ha="center",
                 arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.1))
    ax0.set_title("(A) Factual Precision (Token F1)", fontweight="bold", pad=8)
    ax0.set_xlabel("Recursive Generation ($g$)", fontweight="bold")
    ax0.set_ylabel("Stanford SQuAD Token F1", fontweight="bold")
    ax0.set_xticks(range(0, 6))
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.yaxis.grid(True, linestyle="--", alpha=0.25)
    ax0.xaxis.grid(False)

    # (B) Vault Perplexity
    ax1 = axes[1]
    for arm in SUPPORTED_ARMS:
        sub = df[df["arm"] == arm]
        if sub.empty:
            continue
        c, sym, ls, label = COLORS[arm], MARKER_SYMBOLS[arm], LINE_STYLES[arm], LABELS[arm]
        agg = get_stats(sub, "vault_perplexity")
        ax1.plot(agg["generation"], agg["mean"], linestyle=ls, marker=sym, color=c, label=label,
                 linewidth=2.2, markersize=7.0, markeredgecolor="white", markeredgewidth=0.8)
        if (agg["sem"] > 0).any():
            ax1.fill_between(agg["generation"], agg["mean"] - agg["sem"], agg["mean"] + agg["sem"], color=c, alpha=0.16)
    ax1.set_title("(B) Vault Perplexity (Log Scale)", fontweight="bold", pad=8)
    ax1.set_xlabel("Recursive Generation ($g$)", fontweight="bold")
    ax1.set_ylabel("Perplexity (Held-Out Vault)", fontweight="bold")
    ax1.set_yscale("log")
    ax1.set_xticks(range(0, 6))
    ax1.set_ylim(35, 5000)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.yaxis.grid(True, linestyle="--", alpha=0.25, which="both")
    ax1.xaxis.grid(False)

    # (C) Lexical Diversity
    ax2 = axes[2]
    for arm in SUPPORTED_ARMS:
        sub = df[df["arm"] == arm]
        if sub.empty:
            continue
        c, sym, ls, label = COLORS[arm], MARKER_SYMBOLS[arm], LINE_STYLES[arm], LABELS[arm]
        agg = get_stats(sub, "distinct_1")
        ax2.plot(agg["generation"], agg["mean"], linestyle=ls, marker=sym, color=c, label=label,
                 linewidth=2.2, markersize=7.0, markeredgecolor="white", markeredgewidth=0.8)
        if (agg["sem"] > 0).any():
            ax2.fill_between(agg["generation"], agg["mean"] - agg["sem"], agg["mean"] + agg["sem"], color=c, alpha=0.16)
    ax2.set_title("(C) Lexical Diversity (500-Item Vault)", fontweight="bold", pad=8)
    ax2.set_xlabel("Recursive Generation ($g$)", fontweight="bold")
    ax2.set_ylabel("Held-Out Distinct-1", fontweight="bold")
    ax2.set_xticks(range(0, 6))
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.yaxis.grid(True, linestyle="--", alpha=0.25)
    ax2.xaxis.grid(False)

    # (D) Pass Rate
    ax3 = axes[3]
    for arm in SUPPORTED_ARMS:
        sub = df[df["arm"] == arm]
        if sub.empty:
            continue
        c, sym, ls, label = COLORS[arm], MARKER_SYMBOLS[arm], LINE_STYLES[arm], LABELS[arm]
        agg = get_stats(sub, "pass_rate")
        ax3.plot(agg["generation"], agg["mean"] * 100.0, linestyle=ls, marker=sym, color=c, label=label,
                 linewidth=2.2, markersize=7.0, markeredgecolor="white", markeredgewidth=0.8)
        if (agg["sem"] > 0).any():
            ax3.fill_between(agg["generation"], (agg["mean"] - agg["sem"]) * 100.0, (agg["mean"] + agg["sem"]) * 100.0, color=c, alpha=0.16)
    ax3.axvspan(2.0, 5.0, color="#FEE2E2", alpha=0.28, zorder=0)
    ax3.annotate("Pass Surges\n(13.7% $\\to$ 71.1%)", xy=(4.0, 69.6), xytext=(2.20, 56.0),
                 fontsize=8.2, fontweight="bold", color="#0F766E", ha="center",
                 arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.1))
    ax3.set_title("(D) Filter Pass Rate (%)", fontweight="bold", pad=8)
    ax3.set_xlabel("Recursive Generation ($g$)", fontweight="bold")
    ax3.set_ylabel("Pass Rate (%)", fontweight="bold")
    ax3.set_xticks(range(0, 6))
    ax3.set_ylim(-5, 105)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.yaxis.grid(True, linestyle="--", alpha=0.25)
    ax3.xaxis.grid(False)

    # Unified Global Legend across top of banner (2 rows, larger readable font)
    handles, labels = ax0.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.97),
               ncol=4, frameon=True, facecolor="#ffffff", framealpha=0.96,
               edgecolor="#b0b0b0", fontsize=11.0, handlelength=2.4, columnspacing=1.4)

    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.78])
    safe_savefig(fig, os.path.join(FIGURES_IMG_DIR, "fig1_master_multiseed_horizontal.png"))
    safe_savefig(fig, os.path.join(FIGURES_PDF_DIR, "fig1_master_multiseed_horizontal.pdf"))
    plt.close(fig)
    print("[Plot] Saved Master 1x4 Horizontal Banner: fig1_master_multiseed_horizontal.png/.pdf")


def plot_standalone_figures(df: pd.DataFrame):
    """Plots standalone individual figures with clean, non-overlapping outside legends."""
    # Figure 2: Standalone Factual Precision
    fig, ax = plt.subplots(figsize=(9.2, 5.2), dpi=300)
    for arm in SUPPORTED_ARMS:
        sub = df[df["arm"] == arm]
        if sub.empty:
            continue
        c, sym, ls, label = COLORS[arm], MARKER_SYMBOLS[arm], LINE_STYLES[arm], LABELS[arm]
        agg = get_stats(sub, "vault_f1")
        ax.plot(agg["generation"], agg["mean"], linestyle=ls, marker=sym, color=c, label=label,
                linewidth=2.5, markersize=8, markeredgecolor="white", markeredgewidth=0.8)
        if (agg["sem"] > 0).any():
            ax.fill_between(agg["generation"], agg["mean"] - agg["sem"], agg["mean"] + agg["sem"], color=c, alpha=0.15)
    ax.set_title("Factual Precision Under Recursive Self-Training (5-Seed)", fontweight="bold", pad=10)
    ax.set_xlabel("Recursive Generation ($g$)", fontweight="bold")
    ax.set_ylabel("Stanford SQuAD Token F1", fontweight="bold")
    ax.set_xticks(range(0, 6))
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", frameon=True, facecolor="#ffffff",
              framealpha=0.95, edgecolor="#cccccc", fontsize=9.0)
    plt.tight_layout()
    safe_savefig(fig, os.path.join(FIGURES_IMG_DIR, "fig2_factual_f1_dynamics.png"))
    safe_savefig(fig, os.path.join(FIGURES_PDF_DIR, "fig2_factual_f1_dynamics.pdf"))
    plt.close(fig)
    print("[Plot] Saved Standalone F1: fig2_factual_f1_dynamics.png/.pdf")

    # Figure 3: Standalone Perplexity
    fig, ax = plt.subplots(figsize=(9.2, 5.2), dpi=300)
    for arm in SUPPORTED_ARMS:
        sub = df[df["arm"] == arm]
        if sub.empty:
            continue
        c, sym, ls, label = COLORS[arm], MARKER_SYMBOLS[arm], LINE_STYLES[arm], LABELS[arm]
        agg = get_stats(sub, "vault_perplexity")
        ax.plot(agg["generation"], agg["mean"], linestyle=ls, marker=sym, color=c, label=label,
                linewidth=2.5, markersize=8, markeredgecolor="white", markeredgewidth=0.8)
        if (agg["sem"] > 0).any():
            ax.fill_between(agg["generation"], agg["mean"] - agg["sem"], agg["mean"] + agg["sem"], color=c, alpha=0.15)
    ax.set_title("Vault Perplexity Dynamics Under Recursive Training", fontweight="bold", pad=10)
    ax.set_xlabel("Recursive Generation ($g$)", fontweight="bold")
    ax.set_ylabel("Perplexity (Log Scale)", fontweight="bold")
    ax.set_yscale("log")
    ax.set_xticks(range(0, 6))
    ax.set_ylim(35, 5000)
    ax.grid(True, linestyle="--", alpha=0.35, which="both")
    ax.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", frameon=True, facecolor="#ffffff",
              framealpha=0.95, edgecolor="#cccccc", fontsize=9.0)
    plt.tight_layout()
    safe_savefig(fig, os.path.join(FIGURES_IMG_DIR, "fig3_vault_perplexity_comparison.png"))
    safe_savefig(fig, os.path.join(FIGURES_PDF_DIR, "fig3_vault_perplexity_comparison.pdf"))
    plt.close(fig)
    print("[Plot] Saved Standalone Perplexity: fig3_vault_perplexity_comparison.png/.pdf")

    # Figure 4: Standalone Lexical Diversity
    fig, ax = plt.subplots(figsize=(9.2, 5.2), dpi=300)
    for arm in SUPPORTED_ARMS:
        sub = df[df["arm"] == arm]
        if sub.empty:
            continue
        c, sym, ls, label = COLORS[arm], MARKER_SYMBOLS[arm], LINE_STYLES[arm], LABELS[arm]
        agg = get_stats(sub, "distinct_1")
        ax.plot(agg["generation"], agg["mean"], linestyle=ls, marker=sym, color=c, label=label,
                linewidth=2.5, markersize=8, markeredgecolor="white", markeredgewidth=0.8)
        if (agg["sem"] > 0).any():
            ax.fill_between(agg["generation"], agg["mean"] - agg["sem"], agg["mean"] + agg["sem"], color=c, alpha=0.15)
    ax.set_title("Lexical Diversity Preservation (Distinct-1)", fontweight="bold", pad=10)
    ax.set_xlabel("Recursive Generation ($g$)", fontweight="bold")
    ax.set_ylabel("Distinct-1 Ratio", fontweight="bold")
    ax.set_xticks(range(0, 6))
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", frameon=True, facecolor="#ffffff",
              framealpha=0.95, edgecolor="#cccccc", fontsize=9.0)
    plt.tight_layout()
    safe_savefig(fig, os.path.join(FIGURES_IMG_DIR, "fig4_vocabulary_diversity.png"))
    safe_savefig(fig, os.path.join(FIGURES_PDF_DIR, "fig4_vocabulary_diversity.pdf"))
    plt.close(fig)
    print("[Plot] Saved Standalone Diversity: fig4_vocabulary_diversity.png/.pdf")


def main():
    if not os.path.exists(CSV_PATH):
        print(f"Error: Required results CSV not found at: {CSV_PATH}")
        sys.exit(1)

    df = pd.read_csv(CSV_PATH)
    print(f"Loaded {len(df)} rows across {df['seed'].nunique()} seeds and {df['arm'].nunique()} arms.")

    # 1. Hierarchical seed-level statistics
    compute_hierarchical_seed_statistics(df)

    # 2. Camera-ready LaTeX table
    generate_latex_table(df)

    # 3. Publication figures
    plot_master_4panel(df)
    plot_master_horizontal_banner(df)
    plot_standalone_figures(df)

    print("\n" + "=" * 80)
    print("[SUCCESS] Multi-seed analysis and camera-ready assets successfully updated!")
    print("=" * 80)


if __name__ == "__main__":
    main()
