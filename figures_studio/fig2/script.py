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
da = df[df.panel == "A_rate_threshold"]
db = df[df.panel == "B_margin_sensitivity"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.25), constrained_layout=True)

# Panel (a): Certificate threshold vs service rate target
ax1.plot(da.x, da.y1, color=OI["blue"], lw=2.0, ls="-", label=r"Private rate $r = \log_2(1 + \tau)$")
ax1.axhline(0.22, color=OI["orange"], lw=1.4, ls="--", label=r"Outage target $r^\star = 0.22$")
ax1.axvline(0.16, color=OI["slate"], lw=1.25, ls=":", label=r"Certificate $\tau_i = 0.16$")

tau_req = 2.0 ** 0.22 - 1.0
r_cert = float(np.log2(1.16))
ax1.scatter([0.16], [r_cert], color=OI["blue"], s=48, zorder=5, edgecolor=OI["black"], lw=0.7)
ax1.scatter([tau_req], [0.22], color=OI["orange"], marker="s", s=46, zorder=5, edgecolor=OI["black"], lw=0.7)
ax1.fill_between(
    da.x, da.y1, 0.22,
    where=(da.x >= 0.16) & (da.x <= tau_req),
    color=OI["gold"], alpha=0.35, label=r"Gap ($0.16 \leq \tau < 0.1647$)",
)

add_clean_lateral_callout(
    ax1, xy=(0.16, r_cert), xytext=(0.148, 0.270),
    text=r"Certificate floor:" + "\n" + r"$0.2141 < 0.22$",
    color=OI["blue"], side="left", ha="center", shrinkB=5.0, fontsize=9.0,
)
add_clean_lateral_callout(
    ax1, xy=(tau_req, 0.22), xytext=(0.204, 0.168),
    text=r"Exact rate match:" + "\n" + r"$\tau_r = 0.1647$",
    color=OI["orange"], side="right", ha="center", shrinkB=5.0, fontsize=9.0,
)

ax1.set_xlim(0.10, 0.24)
ax1.set_ylim(0.135, 0.320)
ax1.set_xlabel(r"Private SINR threshold $\tau$")
ax1.set_ylabel(r"Private rate (bits/s/Hz)")
ax1.set_title(r"(a) Certificate Threshold vs. Rate Target", loc="left")
style_axes(ax1)

# Panel (b): Polytope feasibility margin M(kappa) and vertex requirement F(kappa)
ax2.plot(db.x, db.y1, color=OI["blue"], lw=2.0, ls="-", label=r"Min vertex sum $F(\kappa)$")
ax2.plot(db.x, db.y2, color=OI["green"], lw=1.9, ls="-.", label=r"Feasibility margin $M(\kappa) = P - F$")
ax2.axhline(0.0, color=OI["slate"], lw=1.0, ls=":")
ax2.axhline(1.0, color=OI["orange"], lw=1.2, ls="--", label=r"Power budget $P = 1.0$")

idx_zero = int(np.argmin(np.abs(db.y2.values)))
k_crit = float(db.x.values[idx_zero])
ax2.axvspan(0.45, k_crit, color=OI["orange"], alpha=0.10, label=r"Empty polytope ($M < 0$)")

k_umi = 0.906597
f_umi = (0.12 / k_umi) * (1.0 + 0.2 / k_umi) + 0.32 / k_umi
m_umi = 1.0 - f_umi
ax2.scatter([k_umi], [m_umi], color=OI["green"], marker="o", s=50, zorder=5, edgecolor=OI["black"], lw=0.7)
add_clean_lateral_callout(
    ax2, xy=(k_umi, m_umi), xytext=(0.93, 0.80),
    text=r"UMi $\kappa \approx 0.907$" + "\n" + r"$M = 0.485$",
    color=OI["green"], side="right", ha="center", shrinkB=5.0, fontsize=9.0,
)

ax2.set_xlim(0.45, 1.15)
ax2.set_ylim(-0.24, 1.32)
ax2.set_xlabel(r"Symmetric lower-gain bound $\kappa_1 = \kappa_2$")
ax2.set_ylabel(r"Normalized power (units of $P$)")
ax2.set_title(r"(b) Polytope Margin & Vertex Requirement", loc="left")
style_axes(ax2)
place_top_legend(fig, ncol=3, fontsize=9.0)

export_figure(
    fig, HERE, "fig2",
    overleaf_pdf=ROOT / "overleaf_package" / "fig2.pdf",
    source_csvs=[HERE / "plot_data.csv"],
    preset="ieee_journal",
    notes="Theoretical rate-threshold gap and polytope feasibility margin sensitivity.",
)
