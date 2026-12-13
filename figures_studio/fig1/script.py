"""Generate Top-Journal Graphic-Rich Figure 1 for 01_J46_Quantile_Polytope_RSMA.

Exports 100% vector Type-42 PDF to overleaf_package/fig1.pdf plus SVG, 300 DPI PNG,
and provenance.json in figures_studio/fig1/. Zero silent fallbacks.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

PAPER_DIR = Path(__file__).resolve().parents[2]
STUDIO_DIR = PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"
sys.path.insert(0, str(STUDIO_DIR))

from q1_figure_kit import OI, apply_style, export_figure


def rbox(ax, x, y, w, h, fc="white", ec=OI["slate"], lw=1.25, r=0.11, ls="-", zorder=2, alpha=1.0):
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
        alpha=alpha,
    )
    ax.add_patch(p)
    return p


def ortho_arrow(ax, pts, color=OI["slate"], lw=1.60, ls="-", arrow=True, zorder=6):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, solid_capstyle="round", solid_joinstyle="round", zorder=zorder)
    if arrow:
        arr = FancyArrowPatch(
            pts[-2],
            pts[-1],
            arrowstyle="-|>,head_length=6.2,head_width=3.6",
            color=color,
            lw=lw,
            linestyle=ls,
            shrinkA=0,
            shrinkB=0,
            mutation_scale=1.0,
            zorder=zorder + 0.2,
        )
        ax.add_patch(arr)
    else:
        ax.plot(xs[-2:], ys[-2:], color=color, lw=lw, ls=ls, solid_capstyle="round", zorder=zorder)


def draw_db_cylinder(ax, cx, cy, w=0.46, h=0.60, fc=OI["blue_bg"], ec=OI["blue"], zorder=5):
    eh = h * 0.24
    ax.add_patch(Rectangle((cx - w / 2, cy - h / 2 + eh / 2), w, h - eh, fc=fc, ec="none", zorder=zorder))
    ax.add_patch(Ellipse((cx, cy - h / 2 + eh / 2), w, eh, fc=fc, ec=ec, lw=1.10, zorder=zorder + 0.1))
    ax.plot([cx - w / 2, cx - w / 2], [cy - h / 2 + eh / 2, cy + h / 2 - eh / 2], color=ec, lw=1.10, zorder=zorder + 0.2)
    ax.plot([cx + w / 2, cx + w / 2], [cy - h / 2 + eh / 2, cy + h / 2 - eh / 2], color=ec, lw=1.10, zorder=zorder + 0.2)
    ax.add_patch(Arc((cx, cy - 0.02), w, eh * 0.9, theta1=195, theta2=345, color=ec, lw=0.85, zorder=zorder + 0.25))
    ax.add_patch(Ellipse((cx, cy + h / 2 - eh / 2), w, eh, fc="#D6E9FA", ec=ec, lw=1.10, zorder=zorder + 0.3))


def draw_shield_check(ax, cx, cy, s=0.30, fc=OI["green_bg"], ec=OI["green"], zorder=5):
    pts = [
        (cx, cy + s * 0.92),
        (cx + s * 0.78, cy + s * 0.56),
        (cx + s * 0.72, cy - s * 0.12),
        (cx, cy - s * 0.90),
        (cx - s * 0.72, cy - s * 0.12),
        (cx - s * 0.78, cy + s * 0.56),
    ]
    ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=1.25, zorder=zorder))
    ax.plot(
        [cx - s * 0.30, cx - s * 0.06, cx + s * 0.36],
        [cy - s * 0.02, cy - s * 0.26, cy + s * 0.26],
        color=ec,
        lw=1.85,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=zorder + 0.2,
    )


def draw_bs_tower(ax, cx, cy, h=0.72, ec=OI["blue"], zorder=5):
    """Base-station antenna tower glyph with dual-stream radiation arcs."""
    ax.plot([cx - 0.16, cx, cx + 0.16], [cy - h * 0.48, cy + h * 0.32, cy - h * 0.48], color=ec, lw=1.35, zorder=zorder)
    ax.plot([cx - 0.10, cx + 0.10], [cy - h * 0.15, cy - h * 0.15], color=ec, lw=1.05, zorder=zorder)
    ax.add_patch(Circle((cx, cy + h * 0.36), 0.058, fc=OI["orange"], ec=ec, lw=0.95, zorder=zorder + 0.2))
    for rad in (0.20, 0.34):
        ax.add_patch(Arc((cx, cy + h * 0.36), rad * 2, rad * 2, theta1=-32, theta2=32, color=OI["green"], lw=1.15, zorder=zorder + 0.1))
        ax.add_patch(Arc((cx, cy + h * 0.36), rad * 2, rad * 2, theta1=148, theta2=212, color=OI["blue"], lw=1.15, zorder=zorder + 0.1))


def main() -> None:
    apply_style(preset="ieee_journal", base_font=11.0, title_font=12.0, tick_font=10.5, legend_font=10.5)

    # Expanded vertical canvas (8.32 in) with crisp fonts so printed PrMed >= 8.2 pt, Pr25 >= 7.8 pt at 506 pt
    fig, ax = plt.subplots(figsize=(11.8, 8.32))
    ax.set_xlim(0.0, 11.8)
    ax.set_ylim(0.0, 8.32)
    ax.axis("off")

    # =========================================================================
    # LAYER 1 (TOP): PRE-EVALUATION CALIBRATION & QUANTILE POLYTOPE
    # =========================================================================
    y1 = 0.64  # upward shift for Layer 1 to open generous breathing room in Layer 2 & inter-layer bridge
    rbox(ax, 0.12, 4.52 + y1, 11.58, 3.02, fc="#F8FAFC", ec=OI["blue"], lw=1.35, ls="--", r=0.14, zorder=1)
    rbox(ax, 0.28, 7.06 + y1, 9.65, 0.38, fc=OI["blue"], ec="none", r=0.07, zorder=3)
    ax.text(
        5.105,
        7.25 + y1,
        r"Layer 1: Pre-Evaluation Calibration & Quantile Polytope $\mathcal{P}(\kappa)$ (Fixed Before Slot $t$)",
        ha="center",
        va="center",
        fontsize=12.0,
        color="white",
        fontweight="bold",
        zorder=4,
    )

    # Card 1A: Calibration Traces (DB + trace curve)
    rbox(ax, 0.28, 4.70 + y1, 3.02, 2.20, fc="white", ec=OI["blue"], lw=1.15, r=0.10, zorder=3)
    ax.text(1.79, 6.66 + y1, "1. Calibration Traces", ha="center", va="center", fontsize=11.6, fontweight="bold", color=OI["slate"], zorder=5)
    draw_db_cylinder(ax, 0.68, 5.84 + y1, w=0.44, h=0.62, fc=OI["blue_bg"], ec=OI["blue"], zorder=5)
    ax.text(2.12, 6.10 + y1, r"$\{g^{(j)}\}_{j=1}^n$ ($60$–$500$)", ha="center", va="center", fontsize=11.0, color=OI["slate"], zorder=5)
    ax.text(2.12, 5.66 + y1, "Synthetic / Sionna UMi", ha="center", va="center", fontsize=10.6, color=OI["grey"], zorder=5)
    tx = np.linspace(0, 1, 45)
    ty = (4.86 + y1) + 0.22 * (0.5 + 0.35 * np.sin(9 * tx) + 0.15 * np.cos(17 * tx))
    ax.plot(0.48 + 2.62 * tx, ty, color=OI["blue"], lw=1.25, zorder=5)
    ax.text(1.79, 5.28 + y1, r"Evaluation $g_i(t)$ unseen", ha="center", va="center", fontsize=10.8, color=OI["orange"], fontweight="bold", zorder=5)

    # Card 1B: Lower-Tail Gain Calibration (plotted tail PDF + quantile threshold)
    rbox(ax, 3.58, 4.70 + y1, 3.32, 2.20, fc="white", ec=OI["blue"], lw=1.15, r=0.10, zorder=3)
    ax.text(5.24, 6.66 + y1, "2. Lower-Tail Calibration", ha="center", va="center", fontsize=11.6, fontweight="bold", color=OI["slate"], zorder=5)
    px0, py0, pw, ph = 3.78, 5.24 + y1, 2.92, 1.06
    ax.plot([px0, px0 + pw], [py0, py0], color=OI["slate"], lw=0.95, zorder=4)
    gx = np.linspace(0.55, 1.60, 120)
    pdf = np.exp(-0.5 * ((np.log(gx) - 0.10) / 0.15) ** 2) / (gx * 0.15 * np.sqrt(2 * np.pi))
    pdf_n = pdf / pdf.max()
    gx_mapped = px0 + (gx - 0.55) / 1.05 * pw
    gy_mapped = py0 + pdf_n * ph * 0.88
    ax.plot(gx_mapped, gy_mapped, color=OI["blue"], lw=1.55, zorder=5)
    q_x = px0 + (0.90 - 0.55) / 1.05 * pw
    k_x = px0 + (0.78 - 0.55) / 1.05 * pw
    mask_tail = gx <= 0.90
    ax.fill_between(gx_mapped[mask_tail], py0, gy_mapped[mask_tail], color=OI["blue"], alpha=0.22, zorder=4)
    ax.plot([q_x, q_x], [py0, py0 + ph * 0.76], color=OI["blue"], lw=1.25, ls="--", zorder=6)
    ax.plot([k_x, k_x], [py0, py0 + ph * 0.76], color=OI["green"], lw=1.45, ls="-", zorder=6)
    ax.text(q_x, py0 + ph * 0.92, r"$\widehat{q}_{0.10}$", ha="center", va="center", fontsize=11.0, color=OI["blue"], fontweight="bold", zorder=6)
    ax.text(k_x - 0.06, py0 + ph * 0.90, r"$\kappa_i$", ha="right", va="center", fontsize=11.4, color=OI["green"], fontweight="bold", zorder=6)
    ax.text(5.24, 4.94 + y1, r"$\kappa_i = \max\{\widehat{q}_{0.10,i}-0.08,\,0.05\}$", ha="center", va="center", fontsize=10.8, color=OI["slate"], zorder=5)

    # Card 1C: Real 2D Quantile Polytope Plot (p_1 vs p_2 at p_c = p_c^{min})
    rbox(ax, 7.18, 4.70 + y1, 4.36, 2.20, fc="white", ec=OI["green"], lw=1.25, r=0.10, zorder=3)
    ax.text(9.36, 6.66 + y1, r"3. Quantile Polytope $\mathcal{P}(\kappa)$ ($p_c = p_c^{\min}$)", ha="center", va="center", fontsize=11.4, fontweight="bold", color=OI["green"], zorder=5)

    # Plotted 2D polytope axes inside Card 1C (generous lift above p_1 axis!)
    ax_x0, ax_y0, ax_w, ax_h = 7.42, 4.90 + y1, 1.78, 1.38
    ax.plot([ax_x0, ax_x0 + ax_w], [ax_y0, ax_y0], color=OI["slate"], lw=1.0, zorder=4)
    ax.plot([ax_x0, ax_x0], [ax_y0, ax_y0 + ax_h], color=OI["slate"], lw=1.0, zorder=4)
    ax.text(ax_x0 + ax_w + 0.05, ax_y0, r"$p_1$", ha="left", va="center", fontsize=10.8, color=OI["slate"], zorder=5)
    ax.text(ax_x0, ax_y0 + ax_h + 0.05, r"$p_2$", ha="center", va="bottom", fontsize=10.8, color=OI["slate"], zorder=5)

    def p2xy(p1, p2):
        return ax_x0 + (p1 / 1.12) * ax_w, ax_y0 + (p2 / 1.12) * ax_h

    p_min = (0.16 + 0.10 * (0.12 / 0.9066)) / 0.9066
    p_cap = 1.0 - (0.12 / 0.9066)
    v1 = p2xy(p_min, p_min)
    v2 = p2xy(p_cap - p_min, p_min)
    v3 = p2xy(p_min, p_cap - p_min)
    ax.add_patch(Polygon([v1, v2, v3], closed=True, fc=OI["green_bg"], ec=OI["green"], lw=1.55, zorder=5))
    s0, s1 = p2xy(1.0, 0.0), p2xy(0.0, 1.0)
    ax.plot([s0[0], s1[0]], [s0[1], s1[1]], color=OI["grey"], lw=1.05, ls="--", zorder=4.5)

    # Safe-PPO point and fallback projection cleanly lifted ABOVE p_min (well off the p_1 axis line!)
    ws_pt = p2xy(0.42, 0.42)
    raw_pt = p2xy(0.95, 0.92)
    safe_pt = p2xy(0.88, 0.47)
    fb_pt = p2xy(p_cap - p_min, p_min)
    ax.scatter([ws_pt[0]], [ws_pt[1]], s=38, color=OI["green"], edgecolors="white", lw=0.7, zorder=7)
    ax.scatter([raw_pt[0]], [raw_pt[1]], s=36, marker="x", color=OI["orange"], lw=1.7, zorder=7)
    ax.scatter([safe_pt[0]], [safe_pt[1]], s=36, marker="^", color=OI["purple"], zorder=7)
    ax.scatter([fb_pt[0]], [fb_pt[1]], s=36, color=OI["gold"], edgecolors="white", lw=0.7, zorder=7.5)
    # Orthogonal dotted projection enters fb_pt from ABOVE (never near the p_1 axis!)
    ortho_arrow(ax, [safe_pt, (fb_pt[0], safe_pt[1]), (fb_pt[0], fb_pt[1] + 0.048)], color=OI["orange"], lw=1.20, ls=":", zorder=6.5)

    # Clean non-overlapping point labels
    ax.text(ws_pt[0] - 0.14, ws_pt[1] - 0.04, r"$\widetilde{p}$", ha="right", va="center", fontsize=11.0, color=OI["green"], fontweight="bold", zorder=7)
    ax.text(raw_pt[0] - 0.06, raw_pt[1] + 0.07, "Raw PPO", ha="right", va="bottom", fontsize=9.8, color=OI["orange"], fontweight="bold", zorder=7)
    ax.text(safe_pt[0] - 0.04, safe_pt[1] + 0.11, "Safe-PPO", ha="center", va="bottom", fontsize=9.6, color=OI["purple"], fontweight="bold", zorder=7)

    # Concise rules on right half of Card 1C
    ax.text(10.44, 6.18 + y1, r"$A(\kappa)p \leq b(\kappa)$", ha="center", va="center", fontsize=11.2, fontweight="bold", color=OI["slate"], zorder=5)
    ax.text(10.44, 5.78 + y1, r"$\tau_c{=}0.12,\;\tau_i{=}0.16$", ha="center", va="center", fontsize=10.8, color=OI["grey"], zorder=5)
    ax.text(10.44, 5.38 + y1, r"Nonempty $\Leftrightarrow F(\kappa)\leq P$", ha="center", va="center", fontsize=10.5, color=OI["green"], fontweight="bold", zorder=5)
    ax.text(10.44, 4.98 + y1, r"$p_c\to 0$ violates $\mathcal{P}(\kappa)$", ha="center", va="center", fontsize=10.5, color=OI["purple"], zorder=5)

    # Layer 1 orthogonal connectors
    ortho_arrow(ax, [(3.30, 5.80 + y1), (3.58, 5.80 + y1)], color=OI["blue"], lw=1.60)
    ortho_arrow(ax, [(6.90, 5.80 + y1), (7.18, 5.80 + y1)], color=OI["blue"], lw=1.60)

    # =========================================================================
    # LAYER 2 (BOTTOM): RUNTIME ACTION GATE & PHYSICAL RSMA DOWNLINK
    # =========================================================================
    # Outer orange frame spans [0.12, 11.70]; right-hand cards end at 11.16 -> 0.54-wide open routing corridor!
    rbox(ax, 0.12, 0.12, 11.58, 4.40, fc="#FFFBF7", ec=OI["orange"], lw=1.40, ls="--", r=0.14, zorder=1)
    rbox(ax, 0.28, 4.02, 3.90, 0.36, fc=OI["orange"], ec="none", r=0.07, zorder=3)
    ax.text(2.23, 4.20, "Layer 2: Runtime Action Gate", ha="center", va="center", fontsize=11.8, color="white", fontweight="bold", zorder=4)

    # Left Column: 4a Warm Start + BS Tower glyph, 4b PPO/Safe-PPO
    rbox(ax, 0.28, 2.60, 3.22, 1.24, fc="white", ec=OI["slate"], lw=1.15, r=0.09, zorder=3)
    draw_bs_tower(ax, 0.65, 3.22, h=0.72, ec=OI["blue"], zorder=5)
    ax.text(2.20, 3.56, r"4a. Warm Start $\widetilde{p}(Q_t,\kappa)$", ha="center", va="center", fontsize=11.1, fontweight="bold", color=OI["slate"], zorder=5)
    ax.text(2.20, 3.21, r"Common $p_c$ + balanced $p_1,p_2$", ha="center", va="center", fontsize=10.4, color=OI["grey"], zorder=5)
    ax.text(2.20, 2.86, r"UMi: $0\%$ viol., $0.000$ outage", ha="center", va="center", fontsize=10.5, color=OI["green"], fontweight="bold", zorder=5)

    rbox(ax, 0.28, 1.28, 3.22, 1.14, fc="white", ec=OI["purple"], lw=1.15, r=0.09, zorder=3)
    for ny in (1.58, 1.85, 2.12):
        ax.add_patch(Circle((0.55, ny), 0.055, fc=OI["purple_bg"], ec=OI["purple"], lw=0.95, zorder=5))
        ax.plot([0.61, 0.85], [ny, 1.85], color=OI["purple"], lw=0.95, zorder=4.5)
    ax.add_patch(Circle((0.90, 1.85), 0.080, fc=OI["purple_bg"], ec=OI["purple"], lw=1.10, zorder=5))
    ax.text(2.22, 2.16, "4b. PPO / Safe-PPO Policy", ha="center", va="center", fontsize=11.1, fontweight="bold", color=OI["purple"], zorder=5)
    ax.text(2.22, 1.84, r"Observes $(Q_t, g_t, t/T)$", ha="center", va="center", fontsize=10.5, color=OI["slate"], zorder=5)
    ax.text(2.22, 1.52, r"$100\%$ $\mathcal{P}(\kappa)$ breach (raw)", ha="center", va="center", fontsize=10.4, color=OI["orange"], zorder=5)

    # Center Column: 5. Exact Affine Action Verifier (Shield Glyph)
    rbox(ax, 3.90, 1.60, 3.06, 1.94, fc="white", ec=OI["orange"], lw=1.40, r=0.10, zorder=3)
    draw_shield_check(ax, 4.34, 2.57, s=0.30, fc=OI["orange_bg"], ec=OI["orange"], zorder=5)
    ax.text(5.72, 3.22, "5. Exact Affine Verifier", ha="center", va="center", fontsize=11.3, fontweight="bold", color=OI["slate"], zorder=5)
    ax.text(5.72, 2.75, r"$\min_j p_j \geq -10^{-9}$", ha="center", va="center", fontsize=11.0, color=OI["slate"], zorder=5)
    ax.text(5.72, 2.33, r"$\varepsilon_{\max}(p) \leq 10^{-9}$", ha="center", va="center", fontsize=11.2, color=OI["orange"], fontweight="bold", zorder=5)
    ax.text(5.43, 1.86, "Independent of proposer weights", ha="center", va="center", fontsize=10.3, color=OI["grey"], zorder=5)

    # Right Column: 6a Accept & 6b Reduced-Grid Fallback (end at x=11.16 leaving 0.54 right-hand corridor!)
    rbox(ax, 7.60, 2.70, 3.56, 1.18, fc="white", ec=OI["green"], lw=1.20, r=0.09, zorder=3)
    ax.add_patch(Circle((7.91, 3.29), 0.17, fc=OI["green_bg"], ec=OI["green"], lw=1.20, zorder=5))
    ax.plot([7.82, 7.89, 8.01], [3.28, 3.21, 3.37], color=OI["green"], lw=1.75, zorder=6)
    ax.text(9.60, 3.60, "6a. Accept Candidate (1 Call)", ha="center", va="center", fontsize=11.1, fontweight="bold", color=OI["green"], zorder=5)
    ax.text(9.60, 3.27, r"Execute $p_t = \widetilde{p}$ ($100\%$ warm start)", ha="center", va="center", fontsize=10.5, color=OI["slate"], zorder=5)
    ax.text(9.60, 2.94, r"Balanced slack $\Rightarrow 0.000$ outage", ha="center", va="center", fontsize=10.4, color=OI["grey"], zorder=5)

    # Box 6b: taller (h=1.24) with generous bottom margin inside & 0.40 vertical gap above Boundary!
    rbox(ax, 7.60, 1.28, 3.56, 1.24, fc="white", ec=OI["gold"], lw=1.20, r=0.09, zorder=3)
    gx_pts = np.linspace(7.74, 8.10, 5)
    for gxp in gx_pts:
        ax.plot([gxp, gxp], [1.72, 2.04], color=OI["gold"], lw=1.10, zorder=5)
    ax.add_patch(Circle((8.10, 2.04), 0.060, fc=OI["orange"], ec=OI["slate"], lw=0.75, zorder=6))
    ax.text(9.62, 2.24, "6b. 21-Point Fallback (22 Calls)", ha="center", va="center", fontsize=11.1, fontweight="bold", color=OI["gold"], zorder=5)
    ax.text(9.62, 1.90, r"Substitutes $100\%$ of PPO outputs", ha="center", va="center", fontsize=10.5, color=OI["slate"], zorder=5)
    ax.text(9.62, 1.55, r"Solves LP in $\mathcal{P}(\kappa)$ (or $\emptyset$ guard)", ha="center", va="center", fontsize=10.4, color=OI["grey"], zorder=5)

    # Bottom Physical Evaluation Boundary Footer (ends at x=11.16 matching 6a/6b!)
    rbox(ax, 0.28, 0.24, 10.88, 0.64, fc="#F1F5F9", ec=OI["slate"], lw=1.00, r=0.07, zorder=3)
    ax.text(
        5.72,
        0.69,
        r"Physical Evaluation Boundary (realized $g_i(t)$):  $Q_i(t{+}1) = [Q_i(t)+A_i(t)-r_i(p_t,g_i(t))]_+$",
        ha="center",
        va="center",
        fontsize=10.8,
        color=OI["slate"],
        fontweight="bold",
        zorder=5,
    )
    ax.text(
        5.72,
        0.41,
        r"$\tau_i=0.16 < 2^{0.22}-1 \approx 0.1647 \Rightarrow$ private-power slack prevents outage.",
        ha="center",
        va="center",
        fontsize=10.6,
        color=OI["slate"],
        zorder=5,
    )

    # ---- STRICTLY ORTHOGONAL ROUTING ----
    # Cross-layer fixed (A(kappa), b(kappa)) from 1C down to Verifier.north with comfortable padded badge
    ortho_arrow(ax, [(9.36, 4.70 + y1), (9.36, 4.84), (5.43, 4.84), (5.43, 3.54)], color=OI["blue"], lw=1.50, ls="--")
    ax.text(
        7.40,
        4.84,
        r"Fixed $(A(\kappa),\,b(\kappa))$",
        ha="center",
        va="center",
        fontsize=11.0,
        color=OI["blue"],
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.38,rounding_size=0.12", fc="white", ec=OI["blue"], lw=0.85),
        zorder=8,
    )

    # Proposers -> Verifier orthogonal bus
    ortho_arrow(ax, [(3.50, 3.22), (3.70, 3.22), (3.70, 2.82), (3.90, 2.82)], color=OI["slate"], lw=1.50)
    ortho_arrow(ax, [(3.50, 1.85), (3.70, 1.85), (3.70, 2.30), (3.90, 2.30)], color=OI["purple"], lw=1.50)

    # Verifier -> Accept / Fallback orthogonal fork
    ortho_arrow(ax, [(6.96, 2.84), (7.28, 2.84), (7.28, 3.29), (7.60, 3.29)], color=OI["green"], lw=1.55)
    ax.text(7.28, 3.58, "Valid", ha="center", va="center", fontsize=10.8, color=OI["green"], fontweight="bold",
            bbox=dict(fc="#FFFBF7", ec="none", pad=1.0), zorder=7)
    ortho_arrow(ax, [(6.96, 2.30), (7.28, 2.30), (7.28, 1.90), (7.60, 1.90)], color=OI["orange"], lw=1.55)
    ax.text(7.28, 1.60, "Reject", ha="center", va="center", fontsize=10.8, color=OI["orange"], fontweight="bold",
            bbox=dict(fc="#FFFBF7", ec="none", pad=1.0), zorder=7)

    # Fallback -> Boundary: 0.40-tall clean visible vertical dashed shaft + uncrushed ochre arrowhead!
    ortho_arrow(ax, [(9.38, 1.28), (9.38, 0.88)], color=OI["gold"], lw=1.50, ls="--")
    # Accept -> Boundary: wide right-hand corridor at x=11.44 (0.28 shaft entry + 0.26 margin from outer orange frame!)
    ortho_arrow(ax, [(11.16, 3.29), (11.44, 3.29), (11.44, 0.56), (11.16, 0.56)], color=OI["green"], lw=1.50, ls="--")

    out_dir = Path(__file__).resolve().parent
    export_figure(
        fig,
        out_dir=out_dir,
        stem="fig1",
        overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig1.pdf",
        preset="ieee_journal",
        dpi=300,
        notes="V5 Collision-free graphic-rich fig1 (PrMed >= 8.2 pt, Pr25 >= 7.8 pt) with wide routing corridors, crisp fallback/return shafts, padded bridge badge, and lifted polytope markers.",
    )
    print("Generated V5 01_J46 fig1 cleanly.")


if __name__ == "__main__":
    main()
