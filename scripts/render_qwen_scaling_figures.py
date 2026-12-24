"""
Renders two publication-grade figures for the within-family Qwen2.5 scaling sweep (0.5B -> 1.5B -> 3B -> 7B):
  - fig10_qwen_scaling_law.{png,pdf}: 3-panel scaling law (Gen 5 F1, Gen 5 PPL + MeanLen callouts, Neural vs Length AUROC margin)
  - fig11_qwen_generation_trajectories.{png,pdf}: 2x2 grid of Gen 0->5 F1 trajectories across 0.5B, 1.5B, 3B, 7B
"""

import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PDF_DIR = os.path.join(PROJECT_ROOT, "paper", "figures", "pdf")
IMG_DIR = os.path.join(PROJECT_ROOT, "paper", "figures", "images")

SCALE_DIRS = [
    (0.5, "0.5B", os.path.join(PROJECT_ROOT, "results_hybrid", "results_qwen2_5_0_5b_instruct")),
    (1.5, "1.5B", os.path.join(PROJECT_ROOT, "results_1_5b")),
    (3.0, "3B", os.path.join(PROJECT_ROOT, "results_hybrid", "results_qwen2_5_3b_instruct")),
    (7.0, "7B", os.path.join(PROJECT_ROOT, "results_7b")),
]

ARMS = [
    ("Baseline_Unconstrained", "Baseline (Unconstrained)", "#DC2626", "o", "--"),
    ("True_Bicameral_LM", "Bicameral-LM (Ours)", "#0F766E", "s", "-"),
    ("Gold_Mix", "Gold Mix (50% Real)", "#2563EB", "^", "-."),
]


def load_all_data():
    records = {}
    calib = {}
    for params_b, label, d in SCALE_DIRS:
        df = pd.read_csv(os.path.join(d, "rigorous_500vault_multiseed_results_7b.csv"))
        records[label] = df
        with open(os.path.join(d, "auditor_calibration_metrics_7b.json"), "r", encoding="utf-8") as f:
            calib[label] = json.load(f)
    return records, calib


def setup_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "cm",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.labelcolor": "#1E293B",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
    })


def render_fig10_scaling_law(records, calib):
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.7), dpi=600)
    fig.patch.set_facecolor("#FFFFFF")

    xs = np.array([s[0] for s in SCALE_DIRS])
    x_labels = [s[1] for s in SCALE_DIRS]

    # --- Panel A: Gen 5 Vault F1 vs Scale ---
    ax = axes[0]
    for arm_key, arm_lbl, col, mk, ls in ARMS:
        means, stds = [], []
        for _, lbl, _ in SCALE_DIRS:
            sub = records[lbl][(records[lbl]["arm"] == arm_key) & (records[lbl]["generation"] == 5)]
            means.append(sub["vault_f1"].mean())
            stds.append(sub["vault_f1"].std(ddof=1))
        ax.errorbar(xs, means, yerr=stds, label=arm_lbl, color=col, marker=mk,
                    linestyle=ls, linewidth=2.0, markersize=6.5, capsize=3.5, elinewidth=1.2)

    ax.axvspan(0.42, 1.15, color="#FEE2E2", alpha=0.45, zorder=0)
    ax.axvline(1.5, color="#64748B", linestyle=":", linewidth=1.1, zorder=1)
    ax.text(0.72, 0.215, "Brevity\nCollapse", ha="center", va="top", fontsize=8.0, color="#991B1B", fontweight="semibold")
    ax.annotate("Matches Gold Mix\n(0.1944 vs 0.1997)", xy=(7.0, 0.1944), xytext=(3.1, 0.186),
                fontsize=7.8, color="#065F46", fontweight="semibold",
                arrowprops=dict(arrowstyle="->", color="#059669", lw=1.0))

    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels(x_labels)
    ax.minorticks_off()
    ax.set_ylim(0.0, 0.235)
    ax.set_xlabel("Qwen2.5 Model Scale (Parameters)", fontsize=9.5, fontweight="semibold")
    ax.set_ylabel("Gen 5 Vault F1 ($\\uparrow$ better)", fontsize=9.5, fontweight="semibold")
    ax.set_title("(a) Factual Retention Across Scale", fontsize=10.5, fontweight="bold", color="#1E293B", pad=10)
    ax.grid(True, linestyle="--", alpha=0.35, color="#CBD5E1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.0, loc="upper left", bbox_to_anchor=(0.0, 0.80))

    # --- Panel B: Gen 5 Vault Perplexity vs Scale ---
    ax = axes[1]
    for arm_key, arm_lbl, col, mk, ls in ARMS:
        means, stds = [], []
        for _, lbl, _ in SCALE_DIRS:
            sub = records[lbl][(records[lbl]["arm"] == arm_key) & (records[lbl]["generation"] == 5)]
            means.append(sub["vault_perplexity"].mean())
            stds.append(sub["vault_perplexity"].std(ddof=1))
        ax.errorbar(xs, means, yerr=stds, label=arm_lbl, color=col, marker=mk,
                    linestyle=ls, linewidth=2.0, markersize=6.5, capsize=3.5, elinewidth=1.2)

    # Annotate True_Bicameral_LM mean lengths
    bic_lens = []
    for _, lbl, _ in SCALE_DIRS:
        sub = records[lbl][(records[lbl]["arm"] == "True_Bicameral_LM") & (records[lbl]["generation"] == 5)]
        bic_lens.append(sub["mean_length"].mean())
    for x_val, lbl, y_p, mlen in zip(xs, x_labels, [60.0, 30.2, 34.0, 18.4], bic_lens):
        offset_y = 14 if lbl in ("0.5B", "1.5B", "3B") else -16
        ax.annotate(f"Len={mlen:.2f}w", xy=(x_val, y_p), xytext=(0, offset_y),
                    textcoords="offset points", ha="center", fontsize=7.6,
                    color="#065F46" if mlen > 2.0 else "#991B1B", fontweight="semibold",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor="#A7F3D0" if mlen > 2.0 else "#FCA5A5", lw=0.7))

    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels(x_labels)
    ax.minorticks_off()
    ax.set_ylim(0, 145)
    ax.set_xlabel("Qwen2.5 Model Scale (Parameters)", fontsize=9.5, fontweight="semibold")
    ax.set_ylabel("Gen 5 Vault Perplexity ($\\downarrow$ better)", fontsize=9.5, fontweight="semibold")
    ax.set_title("(b) Collapse Prevention & Output Length", fontsize=10.5, fontweight="bold", color="#1E293B", pad=10)
    ax.grid(True, linestyle="--", alpha=0.35, color="#CBD5E1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # --- Panel C: Neural AUROC vs Length-Only AUROC ---
    ax = axes[2]
    bar_scales = ["0.5B", "1.5B", "3B", "7B"]
    neural_vals = [calib[s]["val_auroc"] for s in bar_scales]
    len_vals = [calib[s].get("length_only_auroc_inverted_brevity", np.nan) for s in bar_scales]

    x_pos = np.arange(len(bar_scales))
    w = 0.34
    b1 = ax.bar(x_pos - w / 2, neural_vals, width=w, label="Chamber 2 Neural AUROC", color="#0D9488", edgecolor="#0F766E", linewidth=0.8)
    b2 = ax.bar(x_pos + w / 2, [0 if np.isnan(v) else v for v in len_vals], width=w, label="Length-Only Heuristic AUROC", color="#94A3B8", edgecolor="#64748B", linewidth=0.8)
    for idx, v in enumerate(len_vals):
        if np.isnan(v):
            b2[idx].set_alpha(0.0)
            b2[idx].set_edgecolor("none")

    for i, (nv, lv) in enumerate(zip(neural_vals, len_vals)):
        ax.text(x_pos[i] - w / 2, nv + 0.008, f"{nv:.3f}", ha="center", va="bottom", fontsize=7.6, color="#0F766E", fontweight="bold")
        if not np.isnan(lv):
            ax.text(x_pos[i] + w / 2, lv + 0.008, f"{lv:.3f}", ha="center", va="bottom", fontsize=7.6, color="#475569", fontweight="semibold")
            diff = nv - lv
            tag = f"+{diff:.3f}" if diff >= 0 else f"{diff:.3f}"
            tag_col = "#047857" if diff >= 0 else "#DC2626"
            ax.text(x_pos[i], 0.722, f"$\\Delta$={tag}", ha="center", va="center", fontsize=7.6, color=tag_col, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFFFFF", edgecolor=tag_col, lw=0.7))
        else:
            ax.text(x_pos[i] + w / 2, 0.722, "n/a", ha="center", va="center", fontsize=7.4, color="#64748B", style="italic")

    ax.set_xticks(x_pos)
    ax.set_xticklabels(bar_scales)
    ax.set_ylim(0.70, 0.98)
    ax.set_xlabel("Qwen2.5 Model Scale (Parameters)", fontsize=9.5, fontweight="semibold")
    ax.set_ylabel("Validation AUROC", fontsize=9.5, fontweight="semibold")
    ax.set_title("(c) Semantic Grounding vs. Length Proxy", fontsize=10.5, fontweight="bold", color="#1E293B", pad=10)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35, color="#CBD5E1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=7.8, loc="upper left")

    fig.suptitle("Within-Family Empirical Power-Law Trend (Qwen2.5: 0.5B $\\rightarrow$ 1.5B $\\rightarrow$ 3B $\\rightarrow$ 7B, 3 Seeds)",
                 fontsize=12.0, fontweight="bold", color="#0F172A", y=1.01)
    fig.tight_layout()

    for out_dir, ext in [(PDF_DIR, "pdf"), (IMG_DIR, "png")]:
        os.makedirs(out_dir, exist_ok=True)
        out_p = os.path.join(out_dir, f"fig10_qwen_scaling_law.{ext}")
        fig.savefig(out_p, dpi=600, bbox_inches="tight", pad_inches=0.08)
        print("Saved:", out_p)
    plt.close(fig)


def render_fig11_trajectories(records):
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.0), dpi=600, sharex=True)
    fig.patch.set_facecolor("#FFFFFF")
    axes_flat = axes.flatten()

    titles = [
        ("0.5B", "(a) Qwen2.5-0.5B (Sub-Threshold: Collapses to 1.44w)"),
        ("1.5B", "(b) Qwen2.5-1.5B (Transition Boundary)"),
        ("3B", "(c) Qwen2.5-3B (Stable Self-Improvement)"),
        ("7B", "(d) Qwen2.5-7B (Matches Gold Mix F1)"),
    ]

    for ax, (lbl, title) in zip(axes_flat, titles):
        df = records[lbl]
        for arm_key, arm_lbl, col, mk, ls in ARMS:
            sub = df[df["arm"] == arm_key]
            grp = sub.groupby("generation")["vault_f1"]
            gens = grp.mean().index.to_numpy()
            means = grp.mean().to_numpy()
            stds = grp.std(ddof=1).fillna(0.0).to_numpy()
            ax.plot(gens, means, label=arm_lbl, color=col, marker=mk, linestyle=ls, linewidth=2.0, markersize=5.5)
            ax.fill_between(gens, means - stds, means + stds, color=col, alpha=0.14)

        ax.set_title(title, fontsize=10.2, fontweight="bold", color="#1E293B", pad=8)
        ax.set_xticks([0, 1, 2, 3, 4, 5])
        ax.grid(True, linestyle="--", alpha=0.35, color="#CBD5E1")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[1, 0].set_xlabel("Self-Training Generation", fontsize=10.5, fontweight="bold")
    axes[1, 1].set_xlabel("Self-Training Generation", fontsize=10.5, fontweight="bold")
    axes[0, 0].set_ylabel("Vault F1 ($\\uparrow$ better)", fontsize=10.8, fontweight="bold", labelpad=6)
    axes[1, 0].set_ylabel("Vault F1 ($\\uparrow$ better)", fontsize=10.8, fontweight="bold", labelpad=6)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=3,
               frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=9.8)
    fig.suptitle("Generation-by-Generation Factual Retention Across Qwen2.5 Scales (Mean $\\pm$ 1 SD, 3 Seeds)",
                 fontsize=12.0, fontweight="bold", color="#0F172A", y=1.01)
    fig.tight_layout(rect=[0.02, 0, 1, 0.91])

    for out_dir, ext in [(PDF_DIR, "pdf"), (IMG_DIR, "png")]:
        os.makedirs(out_dir, exist_ok=True)
        out_p = os.path.join(out_dir, f"fig11_qwen_generation_trajectories.{ext}")
        fig.savefig(out_p, dpi=600, bbox_inches="tight", pad_inches=0.08)
        print("Saved:", out_p)
    plt.close(fig)


def main():
    setup_style()
    records, calib = load_all_data()
    render_fig10_scaling_law(records, calib)
    render_fig11_trajectories(records)


if __name__ == "__main__":
    main()
