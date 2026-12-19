"""
Renders Figure 1: Publication-Grade Bicameral-LM Closed-Loop Architecture Diagram
- Authentic Pre-RMSNorm residual topology (RMSNorm -> Sublayer -> Add)
- Authentic RoPE inside attention (not added to token embeddings)
- Outer LoRA fine-tuning feedback loop routed directly to Masked GQA + LoRA
- Strict Isolation rendered as a mathematical invariant card (no dead-end tensor arrow)
- Clean corridor spacing, zero border overlaps, consistent {q}/{a} & N_train=25 notation
- Vector PDF + SVG + 600 DPI PNG export (no JPEG)
"""

import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.path import Path

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PDF_OUT = os.path.join(PROJECT_ROOT, "paper", "figures", "pdf", "fig1_architecture.pdf")
SVG_OUT = os.path.join(PROJECT_ROOT, "paper", "figures", "pdf", "fig1_architecture.svg")
PNG_OUT = os.path.join(PROJECT_ROOT, "paper", "figures", "images", "fig1_architecture.png")


def draw_zone_card(ax, x, y, w, h, fc, ec, ls="-", lw=1.05, radius=0.018, zorder=0):
    shadow = patches.FancyBboxPatch(
        (x + 0.0035, y - 0.0045), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor="#0F172A", edgecolor="none", alpha=0.055, zorder=zorder
    )
    ax.add_patch(shadow)
    card = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linestyle=ls, linewidth=lw, zorder=zorder + 0.5
    )
    ax.add_patch(card)


def draw_box(ax, x, y, w, h, title, subtitle=None, fc="#FFFFFF", ec="#CBD5E1",
             lw=0.95, radius=0.011, title_fs=8.9, sub_fs=7.8,
             title_col="#1E293B", sub_col="#475569", ls="-", zorder=3):
    patch = patches.FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder
    )
    ax.add_patch(patch)
    if subtitle:
        ax.text(x, y + h * 0.18, title, ha="center", va="center",
                fontsize=title_fs, fontweight="semibold", color=title_col, zorder=zorder + 1)
        ax.text(x, y - h * 0.20, subtitle, ha="center", va="center",
                fontsize=sub_fs, color=sub_col, zorder=zorder + 1)
    else:
        ax.text(x, y, title, ha="center", va="center",
                fontsize=title_fs, fontweight="semibold", color=title_col, zorder=zorder + 1)


def draw_arrow(ax, p1, p2, col="#475569", lw=1.15, mscale=10.0, ls="-", zorder=2.5):
    arrow = patches.FancyArrowPatch(
        p1, p2,
        arrowstyle="-|>", mutation_scale=mscale,
        color=col, linewidth=lw, linestyle=ls,
        shrinkA=0, shrinkB=0, zorder=zorder
    )
    ax.add_patch(arrow)


def draw_rounded_route(ax, pts, col="#475569", lw=1.25, r=0.010, ls="-",
                       arrow_end=True, mscale=10.0, zorder=2.5):
    verts = [pts[0]]
    codes = [Path.MOVETO]

    for i in range(1, len(pts) - 1):
        p_prev, p_curr, p_next = pts[i - 1], pts[i], pts[i + 1]
        dx1, dy1 = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
        dx2, dy2 = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
        len1 = (dx1 ** 2 + dy1 ** 2) ** 0.5
        len2 = (dx2 ** 2 + dy2 ** 2) ** 0.5
        cr = min(r, len1 * 0.4, len2 * 0.4)
        if len1 > 0 and len2 > 0 and cr > 1e-6:
            p_in = (p_curr[0] - dx1 / len1 * cr, p_curr[1] - dy1 / len1 * cr)
            p_out = (p_curr[0] + dx2 / len2 * cr, p_curr[1] + dy2 / len2 * cr)
            verts.extend([p_in, p_curr, p_out])
            codes.extend([Path.LINETO, Path.CURVE3, Path.CURVE3])
        else:
            verts.append(p_curr)
            codes.append(Path.LINETO)

    end_pt = pts[-1]
    if arrow_end:
        p_last_prev = pts[-2]
        dx, dy = end_pt[0] - p_last_prev[0], end_pt[1] - p_last_prev[1]
        seg_len = (dx ** 2 + dy ** 2) ** 0.5
        trim = min(0.008, seg_len * 0.4) if seg_len > 0 else 0
        line_end = (end_pt[0] - dx / seg_len * trim, end_pt[1] - dy / seg_len * trim) if seg_len > 0 else end_pt
        verts.append(line_end)
        codes.append(Path.LINETO)
        ax.add_patch(patches.PathPatch(Path(verts, codes), facecolor="none", edgecolor=col, lw=lw, linestyle=ls, zorder=zorder))
        draw_arrow(ax, line_end, end_pt, col=col, lw=lw, mscale=mscale, ls="-", zorder=zorder)
    else:
        verts.append(end_pt)
        codes.append(Path.LINETO)
        ax.add_patch(patches.PathPatch(Path(verts, codes), facecolor="none", edgecolor=col, lw=lw, linestyle=ls, zorder=zorder))


def draw_circle(ax, x, y, r, text, fc="#FFFFFF", ec="#94A3B8", fs=8.8, zorder=4):
    c = patches.Circle((x, y), r, facecolor=fc, edgecolor=ec, linewidth=0.95, zorder=zorder)
    ax.add_patch(c)
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, fontweight="bold", color="#1E293B", zorder=zorder + 1)


def main():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "cm",
    })

    fig, ax = plt.subplots(figsize=(13.6, 8.8), dpi=600)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    # =========================================================================
    # TOP RECURSIVE SELF-TRAINING BANNER & LoRA UPDATE LOOP
    # =========================================================================
    ax.text(0.50, 0.968,
            r"Recursive Self-Training Loop: Admitted Buffer $\mathcal{B}^{(g)}$ ($N_{\mathrm{train}}=25$) $\longrightarrow$ LoRA Fine-Tune $\theta_{\mathrm{gen}}^{(g+1)}$",
            ha="center", va="center", fontsize=10.0, fontweight="bold", color="#0F766E")

    # =========================================================================
    # 3 MAIN ZONE CARDS (Generous corridors between columns)
    # =========================================================================
    # Chamber 1: [0.060 .. 0.328], center xL = 0.201
    draw_zone_card(ax, 0.060, 0.024, 0.268, 0.900, fc="#F5F9FF", ec="#BFDBFE", ls="-", lw=1.05, zorder=0)
    # Firewall:  [0.394 .. 0.610], center xM = 0.502
    draw_zone_card(ax, 0.394, 0.200, 0.216, 0.556, fc="#FFF8F3", ec="#EA580C", ls="--", lw=1.2, zorder=0)
    # Chamber 2: [0.674 .. 0.948], center xR = 0.802
    draw_zone_card(ax, 0.674, 0.120, 0.274, 0.804, fc="#F2FBF7", ec="#A7F3D0", ls="-", lw=1.05, zorder=0)

    xL, xM, xR = 0.201, 0.502, 0.802

    # Column Headers
    ax.text(0.194, 0.901, "CHAMBER 1: SYNTHESIS", ha="center", va="center", fontsize=10.6, fontweight="bold", color="#1E40AF")
    ax.text(0.194, 0.877, "Full-Depth LoRA Generator (Layers 0..L-1)", ha="center", va="center", fontsize=8.1, style="italic", color="#475569")

    ax.text(xM, 0.901, "CORPUS CALLOSUM", ha="center", va="center", fontsize=10.6, fontweight="bold", color="#C2410C")
    ax.text(xM, 0.877, "Frozen Prefix + Gradient Firewall", ha="center", va="center", fontsize=8.1, style="italic", color="#475569")

    ax.text(0.811, 0.901, "CHAMBER 2: AUDITOR", ha="center", va="center", fontsize=10.6, fontweight="bold", color="#047857")
    ax.text(0.811, 0.877, "Decoupled Critic Hemisphere (Layers L/2..L-1)", ha="center", va="center", fontsize=8.1, style="italic", color="#475569")

    # =========================================================================
    # LEFT COLUMN: CHAMBER 1 (Authentic Pre-RMSNorm + RoPE inside Attention)
    # =========================================================================
    draw_box(ax, xL, 0.062, 0.212, 0.052, "Closed-Book Prompt x", "Question: {q} \\n Answer:",
             fc="#FFFFFF", ec="#93C5FD", lw=1.0)
    draw_box(ax, xL, 0.138, 0.206, 0.052, "Token Embedding", "Vocab V | Hidden dim d",
             fc="#FFFFFF", ec="#CBD5E1", lw=0.95)
    draw_arrow(ax, (xL, 0.088), (xL, 0.112), col="#475569")

    # L x Transformer container (Pre-RMSNorm -> Sublayer -> Add)
    rectL = patches.FancyBboxPatch((0.088, 0.192), 0.226, 0.370,
                                   boxstyle="round,pad=0,rounding_size=0.015",
                                   facecolor="#FFFFFF", edgecolor="#94A3B8", linewidth=1.0, zorder=1.5)
    ax.add_patch(rectL)
    ax.text(0.074, 0.377, r"$L\times$", ha="center", va="center", fontsize=10.0, fontweight="bold", color="#334155")

    draw_box(ax, xL, 0.222, 0.165, 0.030, "Pre-RMSNorm", None, fc="#F8FAFC", ec="#CBD5E1", lw=0.85, title_fs=8.2)
    draw_box(ax, xL, 0.286, 0.204, 0.054, "Masked GQA + LoRA",
             r"RoPE on $Q, K$; LoRA $W_q, W_v$ ($r=8, \alpha=16$)",
             fc="#DBEAFE", ec="#3B82F6", lw=1.1, title_col="#1E3A8A", sub_fs=7.3)
    draw_circle(ax, xL, 0.346, 0.011, "+")
    draw_box(ax, xL, 0.392, 0.165, 0.030, "Pre-RMSNorm", None, fc="#F8FAFC", ec="#CBD5E1", lw=0.85, title_fs=8.2)
    draw_box(ax, xL, 0.456, 0.204, 0.050, "SwiGLU Feed-Forward", "Frozen MLP Projections",
             fc="#F8FAFC", ec="#CBD5E1", lw=0.9)
    draw_circle(ax, xL, 0.516, 0.011, "+")

    draw_arrow(ax, (xL, 0.164), (xL, 0.207), col="#475569")
    draw_arrow(ax, (xL, 0.237), (xL, 0.259), col="#475569")
    draw_arrow(ax, (xL, 0.313), (xL, 0.335), col="#475569")
    draw_arrow(ax, (xL, 0.357), (xL, 0.377), col="#475569")
    draw_arrow(ax, (xL, 0.407), (xL, 0.431), col="#475569")
    draw_arrow(ax, (xL, 0.481), (xL, 0.505), col="#475569")

    # Pre-RMSNorm residual skips (branch BEFORE Pre-RMSNorm -> merge at Add (+))
    draw_rounded_route(ax, [(xL, 0.182), (0.095, 0.182), (0.095, 0.346), (xL - 0.011, 0.346)],
                       col="#64748B", lw=0.95, r=0.006, arrow_end=True, mscale=8.0, zorder=2.5)
    draw_rounded_route(ax, [(xL, 0.366), (0.095, 0.366), (0.095, 0.516), (xL - 0.011, 0.516)],
                       col="#64748B", lw=0.95, r=0.006, arrow_end=True, mscale=8.0, zorder=2.5)

    # Top of Chamber 1
    draw_box(ax, xL, 0.598, 0.202, 0.040, "Final RMSNorm + LM Head", None,
             fc="#FFFFFF", ec="#CBD5E1", lw=0.95, title_fs=8.6)
    draw_box(ax, xL, 0.666, 0.214, 0.052, "Nucleus Sample (T=0.70)", "top_p=0.9, max_new_tokens=24",
             fc="#E0E7FF", ec="#6366F1", lw=1.05, title_col="#312E81")
    draw_box(ax, xL, 0.742, 0.214, 0.056, "Sanitize & Draft (K=3)", r"$\hat{y}^{(1)},\hat{y}^{(2)},\hat{y}^{(3)}$ (stop-trimmed)",
             fc="#FFFFFF", ec="#3B82F6", lw=1.05)

    draw_arrow(ax, (xL, 0.527), (xL, 0.578), col="#475569")
    draw_arrow(ax, (xL, 0.618), (xL, 0.640), col="#475569")
    draw_arrow(ax, (xL, 0.692), (xL, 0.714), col="#475569")

    # Outer LoRA Fine-Tune loop routed directly to Masked GQA + LoRA
    loop_col = "#0D9488"
    draw_rounded_route(
        ax,
        [(xR + 0.098, 0.822), (0.964, 0.822), (0.964, 0.942), (0.036, 0.942), (0.036, 0.286), (xL - 0.102, 0.286)],
        col=loop_col, lw=1.45, r=0.015, arrow_end=True, mscale=10.5, zorder=3
    )

    # =========================================================================
    # CENTER COLUMN: CORPUS CALLOSUM FIREWALL
    # =========================================================================
    ax.text(xM, 0.722, "DIGITAL CALLOSUM\nFIREWALL", ha="center", va="center",
            fontsize=9.1, fontweight="bold", color="#C2410C", zorder=3)

    draw_box(ax, xM, 0.628, 0.198, 0.054, "Audit Pair Formatter", "Question: {q} \\n Proposed Answer: {a}",
             fc="#FFFFFF", ec="#FDBA74", lw=0.95, sub_fs=7.2)
    draw_box(ax, xM, 0.512, 0.190, 0.058, "Frozen Prefix Trunk", r"Layers 0..L/2-1 (no_grad, $\nabla\equiv\mathbf{0}$)",
             fc="#F8FAFC", ec="#CBD5E1", lw=0.95)
    draw_box(ax, xM, 0.386, 0.190, 0.064, "Gradient Barrier", r"$h_{\mathrm{callosum}} = \mathrm{detach}(h_{L/2})$",
             fc="#FEE2E2", ec="#DC2626", lw=1.2, title_col="#991B1B")

    # Strict Isolation as an invariant callout card (no dead-end pipeline arrow!)
    draw_box(ax, xM, 0.256, 0.192, 0.062, "Invariant: Strict Isolation",
             r"$\partial \mathcal{L}_{\mathrm{gen}} / \partial \theta_{\mathrm{audit}} \equiv \mathbf{0}$",
             fc="#FFEDD5", ec="#EA580C", lw=1.0, ls=":", title_col="#9A3412", sub_fs=8.8)

    draw_arrow(ax, (xM, 0.601), (xM, 0.541), col="#C2410C", lw=1.15)
    draw_arrow(ax, (xM, 0.483), (xM, 0.418), col="#C2410C", lw=1.15)

    # Raw Drafts pill cleanly centered inside corridor [0.328 .. 0.394]
    draw_rounded_route(
        ax,
        [(xL + 0.107, 0.742), (0.361, 0.742), (0.361, 0.628), (xM - 0.095, 0.628)],
        col="#EA580C", lw=1.25, r=0.011, arrow_end=True, mscale=10.0, zorder=2.5
    )
    draw_box(ax, 0.361, 0.686, 0.054, 0.044, "Raw\nDrafts", None,
             fc="#FFEDD5", ec="#EA580C", lw=0.95, title_fs=7.6, title_col="#9A3412", zorder=4)

    # =========================================================================
    # RIGHT COLUMN: CHAMBER 2 AUDITOR (Authentic Pre-RMSNorm + L/2x Inside)
    # =========================================================================
    rectR = patches.FancyBboxPatch((0.689, 0.214), 0.226, 0.342,
                                   boxstyle="round,pad=0,rounding_size=0.015",
                                   facecolor="#FFFFFF", edgecolor="#94A3B8", linewidth=1.0, zorder=1.5)
    ax.add_patch(rectR)
    ax.text(0.930, 0.385, r"$\frac{L}{2}\times$", ha="center", va="center", fontsize=10.0, fontweight="bold", color="#334155")

    draw_box(ax, xR, 0.244, 0.165, 0.030, "Pre-RMSNorm", None, fc="#F8FAFC", ec="#CBD5E1", lw=0.85, title_fs=8.2)
    draw_box(ax, xR, 0.306, 0.204, 0.052, "Chamber 2 Self-Attn",
             r"Layers $L/2..L{-}1$ (RoPE, Frozen)",
             fc="#F8FAFC", ec="#CBD5E1", lw=0.95, sub_fs=7.5)
    draw_circle(ax, xR, 0.364, 0.011, "+")
    draw_box(ax, xR, 0.408, 0.165, 0.030, "Pre-RMSNorm", None, fc="#F8FAFC", ec="#CBD5E1", lw=0.85, title_fs=8.2)
    draw_box(ax, xR, 0.468, 0.204, 0.048, "SwiGLU Feed-Forward", "Semantic Critic Layers",
             fc="#F8FAFC", ec="#CBD5E1", lw=0.9)
    draw_circle(ax, xR, 0.526, 0.011, "+")

    draw_arrow(ax, (xR, 0.259), (xR, 0.280), col="#475569")
    draw_arrow(ax, (xR, 0.332), (xR, 0.353), col="#475569")
    draw_arrow(ax, (xR, 0.375), (xR, 0.393), col="#475569")
    draw_arrow(ax, (xR, 0.423), (xR, 0.444), col="#475569")
    draw_arrow(ax, (xR, 0.492), (xR, 0.515), col="#475569")

    # Pre-RMSNorm residual skips inside Chamber 2
    draw_rounded_route(ax, [(xR, 0.204), (0.908, 0.204), (0.908, 0.364), (xR + 0.011, 0.364)],
                       col="#64748B", lw=0.95, r=0.006, arrow_end=True, mscale=8.0, zorder=2.5)
    draw_rounded_route(ax, [(xR, 0.382), (0.908, 0.382), (0.908, 0.526), (xR + 0.011, 0.526)],
                       col="#64748B", lw=0.95, r=0.006, arrow_end=True, mscale=8.0, zorder=2.5)

    # Detached Activations pill: green line enters LEFT side, exits straight UP
    pill_w, pill_h, pill_y = 0.152, 0.042, 0.158
    draw_box(ax, xR, pill_y, pill_w, pill_h, "Detached Activations", None,
             fc="#D1FAE5", ec="#059669", lw=1.05, title_fs=8.0, title_col="#065F46", zorder=4)
    draw_rounded_route(
        ax,
        [(xM + 0.095, 0.386), (0.642, 0.386), (0.642, pill_y), (xR - pill_w / 2, pill_y)],
        col="#059669", lw=1.35, r=0.012, arrow_end=True, mscale=10.0, zorder=2.5
    )
    draw_arrow(ax, (xR, pill_y + pill_h / 2), (xR, 0.229), col="#059669", lw=1.35, mscale=10.0, zorder=2.5)

    # Above Chamber 2: MeanPool + MLP -> Verification Score -> Diamond -> Admitted Exemplar
    draw_box(ax, xR, 0.594, 0.208, 0.048, "MeanPool + MLP Head", r"$d \to 256 \to 64 \to 1$ ($\sigma$)",
             fc="#FFFFFF", ec="#CBD5E1", lw=0.95)
    draw_box(ax, xR, 0.660, 0.208, 0.046, "Verification Score", r"$s(x,\hat{y})\in[0,1]$ (Calibrated)",
             fc="#CCFBF1", ec="#0D9488", lw=1.1, title_col="#134E4A")

    dy = 0.736
    diamond = patches.Polygon(
        [(xR, dy + 0.036), (xR + 0.068, dy), (xR, dy - 0.036), (xR - 0.068, dy)],
        facecolor="#FEF3C7", edgecolor="#D97706", linewidth=1.15, zorder=3
    )
    ax.add_patch(diamond)
    ax.text(xR, dy, r"$s \geq \tau$?" + "\n" + r"$(\tau=0.55)$", ha="center", va="center",
            fontsize=8.1, fontweight="bold", color="#78350F", zorder=4)

    draw_box(ax, xR, 0.822, 0.196, 0.052, "Admitted Exemplar",
             r"$(x, \hat{y}^*) \in \mathcal{B}^{(g)}\; (N_{\mathrm{train}}=25)$",
             fc="#D1FAE5", ec="#059669", lw=1.15, title_col="#065F46")

    draw_arrow(ax, (xR, 0.537), (xR, 0.570), col="#475569")
    draw_arrow(ax, (xR, 0.618), (xR, 0.637), col="#475569")
    draw_arrow(ax, (xR, 0.683), (xR, dy - 0.036), col="#0D9488")
    draw_arrow(ax, (xR, dy + 0.036), (xR, 0.796), col="#059669", lw=1.35, mscale=10.0)
    ax.text(xR + 0.030, 0.781, "PASS", ha="center", va="center", fontsize=8.1, fontweight="bold", color="#047857")

    # Dashed red REJECT loop with pill floating cleanly ABOVE the dashed line
    draw_rounded_route(
        ax,
        [(xR - 0.068, dy), (0.642, dy), (0.642, 0.792), (xL, 0.792), (xL, 0.770)],
        col="#DC2626", lw=1.25, r=0.012, ls="--", arrow_end=True, mscale=10.0, zorder=2.5
    )
    ax.text(0.450, 0.820, r"REJECT (retry $k < 3$)", ha="center", va="center",
            fontsize=8.0, fontweight="semibold", color="#DC2626",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor="#FCA5A5", lw=0.85), zorder=4)

    os.makedirs(os.path.dirname(PDF_OUT), exist_ok=True)
    os.makedirs(os.path.dirname(PNG_OUT), exist_ok=True)
    fig.savefig(PDF_OUT, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(SVG_OUT, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(PNG_OUT, dpi=600, bbox_inches="tight", pad_inches=0.14)
    print("Saved technically verified Figure 1:", PDF_OUT, SVG_OUT, PNG_OUT)


if __name__ == "__main__":
    main()
