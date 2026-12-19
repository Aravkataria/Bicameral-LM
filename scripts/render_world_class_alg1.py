"""
Render Algorithm 1 as a clean, publication-grade visual flowchart matching Figures 1 & 2.
Outputs paper/figures/pdf/fig_alg1_loop.pdf and paper/figures/images/fig_alg1_loop.png.
"""
import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PDF_OUT = os.path.join(PROJECT_ROOT, "paper", "figures", "pdf", "fig_alg1_loop.pdf")
PNG_OUT = os.path.join(PROJECT_ROOT, "paper", "figures", "images", "fig_alg1_loop.png")


def card(ax, x, y, w, h, fc, ec, lw=1.1, ls="-", r=0.14, z=2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.03,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(patch)
    return patch


def arrow(ax, x1, y1, x2, y2, color="#475569", lw=1.3, ls="-", rad=0.0, z=4):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.18,head_length=0.28",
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

    fig, ax = plt.subplots(figsize=(6.0, 4.6), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.6)
    ax.axis("off")

    # Outer Generation Loop Container
    card(ax, 0.25, 0.25, 9.5, 7.1, fc="#F8FAFC", ec="#94A3B8", lw=1.2, ls="-", r=0.20, z=1)
    ax.text(5.0, 7.05, r"Generation Loop ($g = 0 \dots G-1$, $G = 5$):   Init $\mathcal{B}^{(g)} \leftarrow \emptyset$",
            ha="center", va="center", fontsize=10.5, fontweight="bold", color="#1E293B", zorder=3)

    # Quota Loop Container
    card(ax, 0.55, 1.35, 8.9, 5.35, fc="#FFFFFF", ec="#CBD5E1", lw=1.0, ls="--", r=0.16, z=1)
    ax.text(5.0, 6.42, r"Fixed-Quota Loop:  while $|\mathcal{B}^{(g)}| < N_{\mathrm{train}} = 25$ and $\mathcal{P}^{(g)} \neq \emptyset$",
            ha="center", va="center", fontsize=9.6, fontweight="semibold", color="#334155", zorder=3)

    # Step 1: Draw prompt
    card(ax, 0.80, 5.30, 3.65, 0.80, fc="#EFF6FF", ec="#2563EB", lw=1.1, r=0.12, z=2)
    ax.text(2.625, 5.82, r"1. Draw Prompt $x \sim \mathcal{P}^{(g)}$", ha="center", va="center",
            fontsize=9.4, fontweight="bold", color="#1E40AF", zorder=3)
    ax.text(2.625, 5.52, r"Reset $s^* \leftarrow -1$ (best draft)", ha="center", va="center",
            fontsize=8.3, color="#475569", zorder=3)

    # Step 2: Inner K=3 Sampling + Firewall + Audit
    card(ax, 4.85, 4.95, 4.40, 1.15, fc="#F0FDFA", ec="#0F766E", lw=1.1, r=0.12, z=2)
    ax.text(7.05, 5.84, r"2. Draft & Audit ($k = 1 \dots 3$)", ha="center", va="center",
            fontsize=9.6, fontweight="bold", color="#115E59", zorder=3)
    ax.text(7.05, 5.50, r"Sample $\hat{y} \sim P_{\theta^{(g)}}(\cdot \mid x)$ ($T = 0.70$)", ha="center", va="center",
            fontsize=8.6, color="#1E293B", zorder=3)
    ax.text(7.05, 5.18, r"$h_{\mathrm{cal}}=\mathrm{detach}(h_{L/2}) \rightarrow s = \mathrm{Audit}(h_{\mathrm{cal}})$",
            ha="center", va="center", fontsize=8.3, color="#0F766E", zorder=3)

    arrow(ax, 4.48, 5.70, 4.82, 5.70, color="#2563EB")

    # Step 3: Gate check
    card(ax, 3.00, 3.45, 4.20, 0.95, fc="#FEFCE8", ec="#D97706", lw=1.2, r=0.14, z=2)
    ax.text(5.10, 4.08, r"3. Acceptance Gate", ha="center", va="center",
            fontsize=9.6, fontweight="bold", color="#92400E", zorder=3)
    ax.text(5.10, 3.72, r"$s \geq \tau = 0.55$  and  non-trivial($\hat{y}$)?", ha="center", va="center",
            fontsize=8.6, fontweight="semibold", color="#78350F", zorder=3)

    arrow(ax, 7.05, 4.92, 5.60, 4.43, color="#0F766E")

    # PASS branch (left)
    card(ax, 0.80, 1.70, 3.85, 1.10, fc="#ECFDF5", ec="#0F766E", lw=1.2, r=0.12, z=2)
    ax.text(2.725, 2.48, r"PASS: Admit to $\mathcal{B}^{(g)}$", ha="center", va="center",
            fontsize=9.4, fontweight="bold", color="#0F766E", zorder=3)
    ax.text(2.725, 2.15, r"$\mathcal{B}^{(g)} \leftarrow \mathcal{B}^{(g)} \cup \{(x, \hat{y})\}$", ha="center", va="center",
            fontsize=8.6, color="#1E293B", zorder=3)
    ax.text(2.725, 1.88, r"Break inner loop; next prompt", ha="center", va="center",
            fontsize=8.0, style="italic", color="#475569", zorder=3)

    # FAIL / RETRY branch (right)
    card(ax, 5.40, 1.70, 3.80, 1.10, fc="#FEF2F2", ec="#DC2626", lw=1.2, r=0.12, z=2)
    ax.text(7.30, 2.48, r"FAIL: Retry $k < 3$ or Reject", ha="center", va="center",
            fontsize=9.3, fontweight="bold", color="#DC2626", zorder=3)
    ax.text(7.30, 2.15, r"Track best $(\hat{y}^*, s^*)$; if $k=3$ fails,", ha="center", va="center",
            fontsize=8.2, color="#1E293B", zorder=3)
    ax.text(7.30, 1.88, r"reject $\hat{y}^*$ (exclude from $\mathcal{B}^{(g)}$)", ha="center", va="center",
            fontsize=8.0, style="italic", color="#475569", zorder=3)

    arrow(ax, 4.10, 3.42, 2.85, 2.83, color="#0F766E")
    ax.text(3.15, 3.16, "Yes", fontsize=8.8, fontweight="bold", color="#0F766E")

    arrow(ax, 6.10, 3.42, 7.20, 2.83, color="#DC2626")
    ax.text(6.85, 3.16, "No", fontsize=8.8, fontweight="bold", color="#DC2626")

    # Retry dashed arrow back up to Step 2
    arrow(ax, 8.90, 2.83, 8.90, 4.92, color="#DC2626", ls="--")
    ax.text(8.52, 3.88, r"$k < 3$", fontsize=8.5, fontweight="bold", color="#DC2626", rotation=90, va="center")

    # Bottom bar: LoRA Update + Vault Eval
    card(ax, 0.80, 0.42, 8.40, 0.76, fc="#EFF6FF", ec="#2563EB", lw=1.2, r=0.12, z=2)
    ax.text(5.0, 0.94, r"4. Buffer Full ($|\mathcal{B}^{(g)}| = 25$):", ha="center", va="center",
            fontsize=9.4, fontweight="bold", color="#1E3A8A", zorder=3)
    ax.text(5.0, 0.62, r"Update LoRA $\theta^{(g+1)}$ (1 ep., Eq. 1) $\rightarrow$ Eval Vault $\mathcal{D}_{\mathrm{vault}}$",
            ha="center", va="center", fontsize=8.6, fontweight="semibold", color="#1E40AF", zorder=3)

    arrow(ax, 2.725, 1.67, 2.725, 1.21, color="#2563EB")

    os.makedirs(os.path.dirname(PDF_OUT), exist_ok=True)
    os.makedirs(os.path.dirname(PNG_OUT), exist_ok=True)
    fig.savefig(PDF_OUT, bbox_inches="tight", pad_inches=0.10)
    fig.savefig(PNG_OUT, bbox_inches="tight", pad_inches=0.10, dpi=300)
    plt.close(fig)
    print(f"[Plot] Saved Algorithm 1 flowchart to {PDF_OUT} and {PNG_OUT}")


if __name__ == "__main__":
    main()
