from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STUDIO_V2 = ROOT.parent / "_SHARED_Q1_STUDIO_V2"
if STUDIO_V2.exists() and str(STUDIO_V2) not in sys.path:
    sys.path.insert(0, str(STUDIO_V2))

from q1_figure_kit import OI, apply_style, style_axes, add_clean_lateral_callout, place_top_legend, export_figure  # noqa: E402

apply_style(preset="ieee_journal", base_font=10.0, title_font=10.4, tick_font=9.5, legend_font=9.0)

df = pd.read_csv(HERE / "plot_data.csv")
da = df[df.row_type == "panelA_summary"]
db = df[df.row_type == "panelB_paired"].sort_values("ep_idx")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.15), constrained_layout=True)

# Panel (a): Certificate violation vs Outage
ax1.axvspan(0.04, 1.08, color=OI["purple"], alpha=0.08)
ax1.axvline(0.0, color=OI["slate"], lw=1.0, ls=":")
ax1.text(0.56, 0.118, r"Invalid-certificate zone ($\mathrm{viol.} > 0$)", fontsize=9.0, color=OI["purple"], ha="center", fontweight="bold")

pts = {
    "verified_learned": ("Verified warm start", OI["blue"], "o", (0.24, 0.015), "left"),
    "exact_robust_dpp": ("Reduced-grid ref.", OI["orange"], "s", (0.36, 0.095), "right"),
    "ppo_verified": ("PPO with verifier", OI["green"], "v", (0.36, 0.058), "right"),
    "ppo_raw": ("PPO raw (invalid)", OI["purple"], "D", (0.78, 0.035), "left"),
}
for m, (lab, col, mk, txt_xy, side) in pts.items():
    row = da[da.method == m].iloc[0]
    xv, yv = float(row.mean_viol), float(row.mean_outage)
    xplot = xv + (0.018 if m == "ppo_verified" else 0.0)
    ax1.scatter([xplot], [yv], color=col, marker=mk, s=64, zorder=5, edgecolor=OI["black"], lw=0.75)
    add_clean_lateral_callout(
        ax1, xy=(xplot, yv), xytext=txt_xy,
        text=f"{lab}\n({xv:.0f}, {yv:.4f})",
        color=col, side=side, ha="center", shrinkB=5.0, fontsize=9.0,
    )

ax1.set_xlim(-0.07, 1.08)
ax1.set_ylim(-0.012, 0.132)
ax1.set_xlabel("Certificate violation fraction")
ax1.set_ylabel("Mean user-slot outage fraction")
ax1.set_title("(a) Admissibility vs. Outage (UMi)", loc="left")
style_axes(ax1)

# Panel (b): Paired 16-Episode Differences
xs = db.ep_idx.values
d_ref = db.exact_robust_dpp.values
d_ver = db.verified_learned.values

ax2.vlines(xs, d_ver, d_ref, color=OI["orange"], alpha=0.70, lw=1.8, label=r"Paired gap $D_e$")
ax2.scatter(xs, d_ref, color=OI["orange"], marker="s", s=36, zorder=4, edgecolor=OI["black"], lw=0.5, label="Reduced-grid / PPO ver.")
ax2.scatter(xs, d_ver, color=OI["blue"], marker="o", s=28, zorder=5, edgecolor=OI["black"], lw=0.5, label="Verified warm start (0)")

ax2.text(
    -0.25, 0.395,
    "8/16 episodes > 0 outage\nMean diff.: 0.08073\n95% CI: [0.0349, 0.1305]",
    fontsize=8.6, color=OI["slate"], va="top",
    bbox=dict(boxstyle="round,pad=0.24", fc="#FFFDF7", ec=OI["orange"], lw=0.8),
)

ax2.set_xticks(np.arange(0, 16, 2))
ax2.set_xlim(-0.7, 15.7)
ax2.set_ylim(-0.015, 0.425)
ax2.set_xlabel("Matched UMi episode index (by episode seed)")
ax2.set_ylabel("Episode user-slot outage fraction")
ax2.set_title(r"(b) Paired Episode Differences ($N = 16$)", loc="left")
style_axes(ax2)
place_top_legend(fig, ncol=3, fontsize=9.0)

export_figure(
    fig, HERE, "fig4",
    overleaf_pdf=ROOT / "overleaf_package" / "fig4.pdf",
    source_csvs=[HERE / "plot_data.csv"],
    preset="ieee_journal",
    notes="Admissibility vs outage and 16 paired UMi episode differences.",
)
