"""
Render World-Class Figure 7 & Figure 8 for Bicameral-LM
Canonical 30-layer SmolLM-135M topology figures:
  - fig7_nn_30layer_monolithic.{png,pdf}: Undivided 30-layer monolithic baseline with unconstrained feedback loop
  - fig8_nn_30layer_bicameral.{png,pdf}: Decoupled 30-layer LoRA generator + Frozen Trunk (Layers 0-14)
    -> CorpusCallosumFirewall.detach(h_15) -> Chamber 2 Auditor (Layers 15-29 + MeanPool + MLP)
"""

import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
IMG_DIR = os.path.join(PROJECT_ROOT, "paper", "figures", "images")
PDF_DIR = os.path.join(PROJECT_ROOT, "paper", "figures", "pdf")


def _configure_rc():
    plt.rcParams.update({
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def draw_card(ax, x, y, w, h, title, sub=None, sub2=None,
              face="#FFFFFF", edge="#94A3B8",
              title_c="#0F172A", sub_c="#475569", sub2_c="#2563EB",
              title_fs=8.5, sub_fs=7.2, sub2_fs=6.8, lw=1.1, z=4):
    box = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.03,rounding_size=0.08",
        facecolor=face, edgecolor=edge, linewidth=lw, zorder=z
    )
    ax.add_patch(box)

    if sub is None and sub2 is None:
        ax.text(x, y, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=title_c, zorder=z + 1)
    elif sub is not None and sub2 is None:
        ax.text(x, y + 0.18 * h, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=title_c, zorder=z + 1)
        ax.text(x, y - 0.20 * h, sub, ha="center", va="center", fontsize=sub_fs, color=sub_c, zorder=z + 1)
    else:
        ax.text(x, y + 0.27 * h, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=title_c, zorder=z + 1)
        ax.text(x, y + 0.02 * h, sub, ha="center", va="center", fontsize=sub_fs, color=sub_c, zorder=z + 1)
        ax.text(x, y - 0.25 * h, sub2, ha="center", va="center", fontsize=sub2_fs, fontweight="bold", color=sub2_c, zorder=z + 1)


def draw_arrow(ax, x1, y1, x2, y2, color="#475569", lw=1.3, z=6, style="-|>", rad=0.0):
    conn = f"arc3,rad={rad}" if abs(rad) > 1e-4 else None
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        connectionstyle=conn, arrowstyle=style, mutation_scale=11,
        color=color, linewidth=lw, zorder=z
    )
    ax.add_patch(arr)


def render_fig7(output_png: str, output_pdf: str):
    _configure_rc()
    fig, ax = plt.subplots(figsize=(14.0, 4.2), dpi=300)
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    hdr = FancyBboxPatch((0.8, 3.35), 12.4, 0.65, boxstyle="round,pad=0.03,rounding_size=0.10", facecolor="#FEE2E2", edgecolor="#DC2626", linewidth=1.3, zorder=2)
    ax.add_patch(hdr)
    ax.text(7.0, 3.76, "MONOLITHIC TRANSFORMER BASELINE: 30 UNDIVIDED LAYERS (SmolLM-135M)", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#991B1B")
    ax.text(7.0, 3.50, r"Shared LoRA Weights $\theta$ across Recursive Generations  |  Unfiltered Error Accumulation $\longrightarrow$ Collapse", ha="center", va="center", fontsize=7.8, color="#B91C1C", fontstyle="italic")

    xs = [1.2, 3.2, 5.2, 7.5, 9.8, 12.0]
    draw_card(ax, xs[0], 2.2, 1.8, 0.9, "Prompt Input", sub=r"$x \sim \mathcal{P}$", sub2=r"Embedding $\mathbb{R}^{576}$", face="#F8FAFC", edge="#CBD5E1", title_c="#1E293B", sub2_c="#475569")
    draw_arrow(ax, xs[0] + 0.9, 2.2, xs[1] - 0.9, 2.2)

    draw_card(ax, xs[1], 2.2, 1.8, 0.9, "Layer 0", sub="Block $L_0$", sub2="GQA + SwiGLU", face="#FFFFFF", edge="#94A3B8")
    draw_arrow(ax, xs[1] + 0.9, 2.2, xs[2] - 0.9, 2.2)

    draw_card(ax, xs[2], 2.2, 1.8, 0.9, "Layer 1", sub="Block $L_1$", sub2="GQA + SwiGLU", face="#FFFFFF", edge="#94A3B8")
    draw_arrow(ax, xs[2] + 0.9, 2.2, xs[3] - 0.9, 2.2, style="->")
    ax.text((xs[2] + xs[3]) / 2, 2.2, "• • •", ha="center", va="center", fontsize=11, fontweight="bold", color="#64748B", bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=1.8), zorder=7)

    draw_card(ax, xs[3], 2.2, 1.8, 0.9, "Layer 15", sub="Block $L_{15}$", sub2="Mid-Trunk", face="#FFFFFF", edge="#94A3B8")
    draw_arrow(ax, xs[3] + 0.9, 2.2, xs[4] - 0.9, 2.2, style="->")
    ax.text((xs[3] + xs[4]) / 2, 2.2, "• • •", ha="center", va="center", fontsize=11, fontweight="bold", color="#64748B", bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=1.8), zorder=7)

    draw_card(ax, xs[4], 2.2, 1.8, 0.9, "Layer 29", sub="Block $L_{29}$", sub2="GQA + SwiGLU", face="#FFFFFF", edge="#94A3B8")
    draw_arrow(ax, xs[4] + 0.9, 2.2, xs[5] - 0.9, 2.2)

    draw_card(ax, xs[5], 2.2, 1.8, 0.9, "Output Logits", sub="Causal LM Head", sub2=r"$P_\theta(\hat{y} \mid x)$", face="#EFF6FF", edge="#93C5FD", title_c="#1E3A8A", sub2_c="#2563EB")

    ax.plot([xs[5], xs[5] + 0.8, xs[5] + 0.8, xs[0] - 0.8, xs[0] - 0.8, xs[0]], [1.75, 1.75, 0.65, 0.65, 1.75, 1.75], color="#DC2626", lw=1.6, zorder=2)
    loop_tag = FancyBboxPatch((2.1, 0.35), 9.8, 0.60, boxstyle="round,pad=0.03,rounding_size=0.08", facecolor="#FEF2F2", edgecolor="#EF4444", linewidth=1.2, zorder=3)
    ax.add_patch(loop_tag)
    ax.text(7.0, 0.72, r"Direct Unconstrained Feedback Loop:  $\mathcal{B}^{(g)} \longrightarrow \theta_{\mathrm{gen}}^{(g+1)}$", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#991B1B", zorder=4)
    ax.text(7.0, 0.48, "Unverified self-generated completions degrade factual precision across recursive generations", ha="center", va="center", fontsize=7.2, color="#7F1D1D", zorder=4)

    os.makedirs(os.path.dirname(output_png), exist_ok=True)
    os.makedirs(os.path.dirname(output_pdf), exist_ok=True)
    fig.savefig(output_png, dpi=600, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(output_pdf, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Rendered Fig 7: {output_png} and {output_pdf}")


def render_fig8(output_png: str, output_pdf: str):
    _configure_rc()
    fig, ax = plt.subplots(figsize=(15.2, 4.9), dpi=300)
    ax.set_xlim(0, 15.2)
    ax.set_ylim(0, 4.9)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    hdr = FancyBboxPatch((0.6, 4.02), 14.0, 0.68, boxstyle="round,pad=0.03,rounding_size=0.10", facecolor="#ECFDF5", edgecolor="#10B981", linewidth=1.3, zorder=2)
    ax.add_patch(hdr)
    ax.text(7.6, 4.44, "BICAMERAL ARCHITECTURE: 30-LAYER GENERATOR + DECOUPLED 15+15 AUDITOR", ha="center", va="center", fontsize=9.6, fontweight="bold", color="#065F46")
    ax.text(7.6, 4.18, r"Generative Updates Restricted to LoRA Adapters  |  Auditor Insulated via Frozen Trunk & Detached Corpus Callosum ($\nabla_{\theta_{\mathrm{audit}}}\mathcal{L}_{\mathrm{gen}} \equiv \mathbf{0}$)", ha="center", va="center", fontsize=7.7, color="#059669", fontstyle="italic")

    # Zone 1: Generator (30 Layers)
    g_box = FancyBboxPatch((0.55, 1.38), 4.35, 2.30, boxstyle="round,pad=0.04,rounding_size=0.12", facecolor="#F8FAFC", edgecolor="#93C5FD", linewidth=1.2, zorder=1)
    ax.add_patch(g_box)
    ax.text(2.725, 3.43, "GENERATOR (30 LAYERS + LoRA)", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#1E3A8A")

    draw_card(ax, 1.50, 2.35, 1.55, 1.25, "Prompt $x$", sub="Closed-Book", sub2=r"No Context", face="#FFFFFF", edge="#CBD5E1")
    draw_arrow(ax, 2.30, 2.35, 2.68, 2.35)
    draw_card(ax, 3.72, 2.35, 1.95, 1.25, "Causal LM", sub="Layers 0-29 + LoRA", sub2=r"Draft $\hat{y}$ ($T=0.70$)", face="#EFF6FF", edge="#3B82F6", title_c="#1E3A8A", sub2_c="#1D4ED8")

    # Arrow Generator -> Frozen Trunk + Callosum
    draw_arrow(ax, 4.72, 2.35, 5.25, 2.35, color="#D97706", lw=1.6)

    # Zone 2: Frozen Trunk (Layers 0-14) -> Corpus Callosum detach(h_15)
    c_box = FancyBboxPatch((5.25, 1.38), 4.65, 2.30, boxstyle="round,pad=0.04,rounding_size=0.12", facecolor="#FFF5F5", edgecolor="#FDA4AF", linewidth=1.3, linestyle="--", zorder=1)
    ax.add_patch(c_box)
    ax.text(7.575, 3.43, "FROZEN TRUNK & CALLOSAL FIREWALL", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#9F1239")

    draw_card(ax, 6.40, 2.35, 1.95, 1.25, "Frozen Trunk", sub="Layers 0-14", sub2=r"no_grad ($\nabla_\theta \equiv \mathbf{0}$)", face="#FFFFFF", edge="#94A3B8", title_c="#1E293B", sub2_c="#475569")
    draw_arrow(ax, 7.40, 2.35, 7.80, 2.35, color="#E11D48", lw=1.5)
    draw_card(ax, 8.78, 2.35, 1.85, 1.25, "Callosum", sub=r"$h_{15} = f_{\mathrm{trunk}}([x\parallel\hat{y}])$", sub2=r"detach($h_{15}$): $\nabla \equiv \mathbf{0}$", face="#FFF1F2", edge="#E11D48", title_c="#881337", sub2_c="#9F1239")

    # Arrow Callosum -> Chamber 2
    draw_arrow(ax, 9.73, 2.35, 10.25, 2.35, color="#059669", lw=1.6)

    # Zone 3: Chamber 2 (Layers 15-29 + MeanPool + MLP Head)
    a_box = FancyBboxPatch((10.25, 1.38), 4.40, 2.30, boxstyle="round,pad=0.04,rounding_size=0.12", facecolor="#F0FDF4", edgecolor="#86EFAC", linewidth=1.2, zorder=1)
    ax.add_patch(a_box)
    ax.text(12.45, 3.43, "CHAMBER 2 AUDITOR (LAYERS 15-29)", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#065F46")

    draw_card(ax, 11.32, 2.35, 1.80, 1.25, "Chamber 2", sub="Layers 15-29", sub2="+ RMSNorm", face="#FFFFFF", edge="#34D399", title_c="#064E3B", sub2_c="#047857")
    draw_arrow(ax, 12.25, 2.35, 12.60, 2.35, color="#059669", lw=1.5)
    draw_card(ax, 13.55, 2.35, 1.80, 1.25, "MeanPool + MLP", sub=r"576$\to$256$\to$64$\to$1", sub2=r"Gate $s \geq 0.55$", face="#DCFCE7", edge="#10B981", title_c="#064E3B", sub2_c="#047857")

    # Feedback Loop (Bottom)
    ax.plot([13.55, 13.55, 3.72, 3.72], [1.70, 0.72, 0.72, 1.70], color="#16A34A", lw=1.6, zorder=2)
    loop_tag = FancyBboxPatch((3.9, 0.42), 8.9, 0.56, boxstyle="round,pad=0.03,rounding_size=0.08", facecolor="#ECFDF5", edgecolor="#10B981", linewidth=1.2, zorder=3)
    ax.add_patch(loop_tag)
    ax.text(8.35, 0.77, r"Admitted Buffer $\mathcal{B}^{(g)}$ ($N_{\mathrm{train}}=25$) $\longrightarrow$ Prompt-Masked LoRA Update on Generator", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#065F46", zorder=4)
    ax.text(8.35, 0.55, r"Strict gradient firewall ($\nabla_{\theta_{\mathrm{audit}}}\mathcal{L}_{\mathrm{gen}} \equiv \mathbf{0}$) preserves static verifier weights", ha="center", va="center", fontsize=7.2, color="#047857", zorder=4)

    os.makedirs(os.path.dirname(output_png), exist_ok=True)
    os.makedirs(os.path.dirname(output_pdf), exist_ok=True)
    fig.savefig(output_png, dpi=600, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(output_pdf, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Rendered Fig 8: {output_png} and {output_pdf}")


if __name__ == "__main__":
    render_fig7(
        os.path.join(IMG_DIR, "fig7_nn_30layer_monolithic.png"),
        os.path.join(PDF_DIR, "fig7_nn_30layer_monolithic.pdf"),
    )
    render_fig8(
        os.path.join(IMG_DIR, "fig8_nn_30layer_bicameral.png"),
        os.path.join(PDF_DIR, "fig8_nn_30layer_bicameral.pdf"),
    )
