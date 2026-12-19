"""
Render Figure 2: Monolithic Self-Critique vs. Bicameral-LM Topology Comparison
Matches Figure 1's rounded-card, pastel-zone, and #0F766E / #2563EB / #DC2626 visual identity.
"""
import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PDF_OUT = os.path.join(PROJECT_ROOT, "paper", "figures", "pdf", "fig2_neural_network_topologies.pdf")
PNG_OUT = os.path.join(PROJECT_ROOT, "paper", "figures", "images", "fig2_neural_network_topologies.png")


def card(ax, x, y, w, h, fc, ec, lw=1.2, ls="-", r=0.18, z=1):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.04,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(patch)
    return patch


def arrow(ax, x1, y1, x2, y2, color="#475569", lw=1.4, ls="-", rad=0.0, z=4):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.22,head_length=0.35",
            color=color, lw=lw, linestyle=ls,
            connectionstyle=f"arc3,rad={rad}",
        ),
        zorder=z,
    )


def main():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "cm",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, ax = plt.subplots(figsize=(9.2, 4.3), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.7)
    ax.axis("off")

    # Left Card: Monolithic Self-Critique (Shared Mutable Backbone)
    card(ax, 0.15, 0.2, 4.55, 4.25, fc="#FEF2F2", ec="#DC2626", lw=1.4, r=0.22, z=1)
    ax.text(2.425, 4.18, "MONOLITHIC SELF-CRITIQUE", ha="center", va="center",
            fontsize=9.6, fontweight="bold", color="#991B1B", zorder=3)
    ax.text(2.425, 3.88, "Shared Mutable Weights (Epistemic Echo Chamber)", ha="center", va="center",
            fontsize=7.7, style="italic", color="#B91C1C", zorder=3)

    card(ax, 0.65, 0.45, 3.55, 0.55, fc="#FFFFFF", ec="#CBD5E1", lw=1.0, r=0.12, z=2)
    ax.text(2.425, 0.725, "Prompt x  ->  Token Embedding + RoPE", ha="center", va="center",
            fontsize=8.0, fontweight="semibold", color="#1E293B", zorder=3)

    card(ax, 0.65, 1.35, 3.55, 1.05, fc="#FEE2E2", ec="#EF4444", lw=1.1, r=0.14, z=2)
    ax.text(2.425, 2.08, "Shared L-Layer Backbone (Layers 0..L-1)", ha="center", va="center",
            fontsize=8.3, fontweight="bold", color="#7F1D1D", zorder=3)
    ax.text(2.425, 1.72, "Same mutable parameters generate & critique", ha="center", va="center",
            fontsize=7.4, color="#991B1B", zorder=3)

    card(ax, 0.45, 2.85, 1.75, 0.65, fc="#FFFFFF", ec="#DC2626", lw=1.1, r=0.12, z=2)
    ax.text(1.325, 3.25, "LM Head", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1E293B", zorder=3)
    ax.text(1.325, 3.01, "Drafts y", ha="center", va="center", fontsize=7.2, color="#475569", zorder=3)

    card(ax, 2.65, 2.85, 1.75, 0.65, fc="#FFFFFF", ec="#DC2626", lw=1.1, r=0.12, z=2)
    ax.text(3.525, 3.25, "Self-Critique", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1E293B", zorder=3)
    ax.text(3.525, 3.01, "Shared Gradient", ha="center", va="center", fontsize=7.2, color="#DC2626", fontweight="semibold", zorder=3)

    arrow(ax, 2.425, 1.02, 2.425, 1.33, color="#475569")
    arrow(ax, 1.75, 2.42, 1.325, 2.83, color="#DC2626")
    arrow(ax, 3.10, 2.42, 3.525, 2.83, color="#DC2626")
    arrow(ax, 3.525, 2.83, 3.10, 2.42, color="#DC2626", ls="--", rad=-0.25)
    ax.text(4.02, 2.62, "Drift\nLeak", ha="center", va="center", fontsize=7.0, color="#DC2626", fontweight="bold")

    # Right Card: Bicameral-LM (Gradient-Isolated Topology)
    card(ax, 5.10, 0.2, 4.75, 4.25, fc="#F0FDFA", ec="#0F766E", lw=1.4, r=0.22, z=1)
    ax.text(7.475, 4.18, "BICAMERAL-LM TOPOLOGY", ha="center", va="center",
            fontsize=9.6, fontweight="bold", color="#115E59", zorder=3)
    ax.text(7.475, 3.88, "Full-Depth Generator + Detach-Isolated Critic", ha="center", va="center",
            fontsize=7.7, style="italic", color="#0F766E", zorder=3)

    # Chamber 1 (Generator)
    card(ax, 5.30, 0.48, 2.00, 3.05, fc="#EFF6FF", ec="#2563EB", lw=1.1, r=0.14, z=2)
    ax.text(6.30, 3.30, "Chamber 1: Generator", ha="center", va="center",
            fontsize=8.1, fontweight="bold", color="#1E40AF", zorder=3)
    ax.text(6.30, 3.05, "Full L Layers + LoRA", ha="center", va="center",
            fontsize=7.2, color="#2563EB", zorder=3)
    card(ax, 5.45, 2.18, 1.70, 0.62, fc="#FFFFFF", ec="#93C5FD", lw=1.0, r=0.10, z=3)
    ax.text(6.30, 2.49, "Layers 0..L-1\n(Trainable LoRA)", ha="center", va="center",
            fontsize=7.2, color="#1E293B", zorder=4)
    card(ax, 5.45, 0.72, 1.70, 0.62, fc="#FFFFFF", ec="#93C5FD", lw=1.0, r=0.10, z=3)
    ax.text(6.30, 1.03, "Drafts y -> Sanitize", ha="center", va="center",
            fontsize=7.2, color="#1E293B", zorder=4)
    arrow(ax, 6.30, 2.16, 6.30, 1.36, color="#2563EB")

    # Chamber 2 (Auditor)
    card(ax, 7.65, 0.48, 2.00, 3.05, fc="#ECFDF5", ec="#0F766E", lw=1.1, r=0.14, z=2)
    ax.text(8.65, 3.30, "Chamber 2: Auditor", ha="center", va="center",
            fontsize=8.1, fontweight="bold", color="#115E59", zorder=3)
    ax.text(8.65, 3.05, "Frozen Prefix + Critic", ha="center", va="center",
            fontsize=7.2, color="#0F766E", zorder=3)
    card(ax, 7.80, 0.72, 1.70, 0.62, fc="#FFFFFF", ec="#CBD5E1", lw=1.0, r=0.10, z=3)
    ax.text(8.65, 1.03, "Frozen Layers 0..L/2-1\n(no_grad)", ha="center", va="center",
            fontsize=7.1, color="#475569", zorder=4)

    # Callosal Firewall bar
    card(ax, 7.80, 1.56, 1.70, 0.42, fc="#FEF2F2", ec="#DC2626", lw=1.1, ls="--", r=0.08, z=3)
    ax.text(8.65, 1.77, r"detach(h)  |  $\nabla=0$", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color="#991B1B", zorder=4)

    card(ax, 7.80, 2.20, 1.70, 0.62, fc="#FFFFFF", ec="#5EEAD4", lw=1.0, r=0.10, z=3)
    ax.text(8.65, 2.51, "Layers L/2..L-1\n+ MeanPool MLP -> s", ha="center", va="center",
            fontsize=7.1, color="#115E59", fontweight="semibold", zorder=4)

    arrow(ax, 7.18, 1.03, 7.78, 1.03, color="#0F766E")
    arrow(ax, 8.65, 1.36, 8.65, 1.54, color="#0F766E")
    arrow(ax, 8.65, 2.00, 8.65, 2.18, color="#0F766E")

    os.makedirs(os.path.dirname(PDF_OUT), exist_ok=True)
    os.makedirs(os.path.dirname(PNG_OUT), exist_ok=True)
    fig.savefig(PDF_OUT, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(PNG_OUT, bbox_inches="tight", pad_inches=0.12, dpi=300)
    plt.close(fig)
    print(f"[Plot] Saved unified Figure 2 to {PDF_OUT} and {PNG_OUT}")


if __name__ == "__main__":
    main()
