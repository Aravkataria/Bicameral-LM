"""Render compact Page-1 teaser figure (fig0_teaser.pdf/png) for IJCAI 2027."""

import os
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": "#0F172A",
    }
)


def main() -> None:
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pdf_out = os.path.join(base_dir, "paper", "figures", "pdf", "fig0_teaser.pdf")
    png_out = os.path.join(base_dir, "paper", "figures", "images", "fig0_teaser.png")
    os.makedirs(os.path.dirname(pdf_out), exist_ok=True)
    os.makedirs(os.path.dirname(png_out), exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(3.85, 2.20),
        gridspec_kw={"width_ratios": [1.05, 1.15], "wspace": 0.44},
    )

    # Panel (a): Gen 5 Token F1 — 135M collapse vs 7B equivalence to Gold Mix
    labels = ["135M\nBicam.", "7B\nBase.", "7B\nBicam.", "7B\nGold"]
    vals = [0.0002, 0.0914, 0.1944, 0.1997]
    colors = ["#DC2626", "#94A3B8", "#0F766E", "#2563EB"]
    x = np.arange(len(labels))
    bars = ax1.bar(x, vals, width=0.58, color=colors, edgecolor="none", zorder=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=6.5, linespacing=0.95)
    ax1.set_ylim(0, 0.255)
    ax1.set_yticks([0.0, 0.1, 0.2])
    ax1.tick_params(axis="y", labelsize=6.5, pad=2)
    ax1.set_ylabel("Gen 5 Token F1", fontsize=7.2, fontweight="bold", labelpad=2)
    ax1.set_title("(a) Collapse vs. 7B Parity", fontsize=7.5, fontweight="bold", pad=5)
    ax1.grid(axis="y", linestyle="--", alpha=0.28, zorder=0)
    ax1.spines[["top", "right"]].set_visible(False)

    annotations = ['0.0002\n("A")', "0.091", "0.194", "0.200"]
    for bar, txt, col in zip(bars, annotations, colors):
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.007,
            txt,
            ha="center",
            va="bottom",
            fontsize=6.0,
            fontweight="bold" if col != "#94A3B8" else "normal",
            color=col if col != "#94A3B8" else "#475569",
            linespacing=0.95,
        )

    # Panel (b): Phase Transition (Delta AUROC = Neural - Length) across Qwen2.5
    scales = np.array([0.5, 1.5, 3.0, 7.0])
    delta_auroc = np.array([-0.0074, 0.0721, 0.0985, 0.0769])

    ax2.axvspan(0.42, 0.82, color="#FEE2E2", alpha=0.55, zorder=0)
    ax2.axvspan(0.82, 8.2, color="#CCFBF1", alpha=0.45, zorder=0)
    ax2.axvspan(0.66, 0.82, color="#F59E0B", alpha=0.25, zorder=1)
    ax2.axhline(0.0, color="#64748B", linestyle="--", linewidth=0.8, zorder=2)

    ax2.plot(
        scales,
        delta_auroc,
        color="#0F766E",
        marker="o",
        markersize=4.5,
        linewidth=1.7,
        zorder=4,
    )
    ax2.scatter([0.5], [-0.0074], color="#DC2626", s=26, zorder=5)

    ax2.set_xscale("log")
    ax2.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax2.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax2.set_xlim(0.42, 8.2)
    ax2.set_xticks([0.5, 1.5, 3.0, 7.0])
    ax2.set_xticklabels(["0.5B", "1.5B", "3B", "7B"], fontsize=6.5)
    ax2.set_ylim(-0.040, 0.125)
    ax2.set_yticks([0.0, 0.05, 0.10])
    ax2.tick_params(axis="y", labelsize=6.5, pad=2)
    ax2.set_xlabel("Model Parameters", fontsize=7.2, fontweight="bold", labelpad=2)
    ax2.set_ylabel(r"$\Delta_{\mathrm{AUROC}}$ (Neural$-$Len)", fontsize=7.0, fontweight="bold", labelpad=2)
    ax2.set_title("(b) Phase Transition", fontsize=7.5, fontweight="bold", pad=5)
    ax2.grid(axis="y", linestyle="--", alpha=0.28, zorder=0)
    ax2.spines[["top", "right"]].set_visible(False)

    ax2.text(0.46, -0.036, "Brevity\nHack", fontsize=5.8, color="#B91C1C", fontweight="bold", ha="left", va="bottom", linespacing=0.95)
    ax2.text(3.2, 0.014, "Semantic\nGrounding", fontsize=5.8, color="#0F766E", fontweight="bold", ha="center", va="bottom", linespacing=0.95)
    ax2.text(0.74, 0.114, r"$N_{\mathrm{crit}}$", fontsize=6.2, color="#B45309", fontweight="bold", ha="center", va="top")

    fig.savefig(pdf_out, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(png_out, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("[OK] Saved teaser:", pdf_out, "and", png_out)


if __name__ == "__main__":
    main()
