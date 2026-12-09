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
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.55), gridspec_kw={"width_ratios": [1.05, 1.05]}, constrained_layout=True)

# Panel (a): 2D Cross-section of P(kappa) on Sionna UMi (from safe_ppo_report kappa = (0.909982, 0.902118))
k1, k2 = 0.9099823706742665, 0.9021182061156269
tau_c, tau_i, xi = 0.12, 0.16, 0.10
pc_min = tau_c / k1
xx = np.linspace(0.0, 0.40, 400)
p1_min = (tau_i + xi * xx) / k1
p2_min = (tau_i + xi * xx) / k2
p1_max = 1.0 - xx - p2_min
mask = (xx >= pc_min) & (p1_max >= p1_min)

ax1.axvspan(0.0, pc_min, color=OI["purple"], alpha=0.10, label=r"Invalid $p_c < \tau_c/\kappa_1$")
ax1.fill_between(xx[mask], p1_min[mask], p1_max[mask], color=OI["sky"], alpha=0.28, label=r"Feasible slice $\mathcal{P}(\kappa)$")
ax1.plot(xx, p1_min, color=OI["blue"], lw=2.0, ls="-", label=r"Private bound $p_{1,\min}$")
ax1.plot(xx, p1_max, color=OI["orange"], lw=2.0, ls="--", label=r"Budget cap $1 - p_c - p_{2,\min}$")
ax1.axvline(pc_min, color=OI["slate"], lw=1.3, ls=":")

pc_warm = pc_min + 0.01
p1_warm = 0.5 * (1.0 - pc_warm)
p1_vertex = (tau_i + xi * pc_min) / k1

ax1.scatter([pc_warm], [p1_warm], color=OI["green"], marker="o", s=60, zorder=6, edgecolor=OI["black"], lw=0.75)
ax1.scatter([pc_min], [p1_vertex], color=OI["orange"], marker="s", s=56, zorder=6, edgecolor=OI["black"], lw=0.75)
ax1.scatter([0.005], [0.50], color=OI["purple"], marker="^", s=64, zorder=6, edgecolor=OI["black"], lw=0.75)

add_clean_lateral_callout(
    ax1, xy=(pc_warm, p1_warm), xytext=(0.265, 0.720),
    text=r"Warm start" + "\n" + r"$g_{\mathrm{crit}} = 0.391$",
    color=OI["green"], side="right", ha="center", shrinkB=5.0, fontsize=9.0,
)
add_clean_lateral_callout(
    ax1, xy=(pc_min, p1_vertex), xytext=(0.275, 0.335),
    text=r"Ref. min vertex" + "\n" + r"$g_{\mathrm{crit}} = 0.873$",
    color=OI["orange"], side="right", ha="center", shrinkB=5.0, fontsize=9.0,
)
add_clean_lateral_callout(
    ax1, xy=(0.005, 0.50), xytext=(0.095, 0.730),
    text=r"Simplex/Lag." + "\n" + r"$p_c \to 0$ (rej.)",
    color=OI["purple"], side="right", ha="center", shrinkB=5.0, fontsize=9.0,
)

ax1.set_xlim(-0.015, 0.39)
ax1.set_ylim(0.14, 0.94)
ax1.set_xlabel(r"Common-stream power $p_c$")
ax1.set_ylabel(r"Private-stream power $p_1$")
ax1.set_title(r"(a) Polytope Slice $\mathcal{P}(\kappa)$ (UMi)", loc="left")
style_axes(ax1)

# Panel (b): 5-Seed Safe-PPO vs Polytope-Verified Sum-Rate (Sionna UMi & Synthetic)
methods = [
    ("ppo_raw", r"PPO raw" + "\n" + r"($P{=}2.37$, viol. $P, \mathcal{P}$)"),
    ("ppo_simplex", r"Simplex Safe-PPO" + "\n" + r"($0$ out., $100\%$ $\mathcal{P}$ viol.)"),
    ("ppo_lagrangian", r"Lagrangian Safe-PPO" + "\n" + r"($0$ out., $100\%$ $\mathcal{P}$ viol.)"),
    ("verified_learned", r"Verified warm start" + "\n" + r"($0\%$ $\mathcal{P}$ viol., $0$ UMi out.)"),
    ("ppo_simplex_verified", r"Safe-PPO + Gate" + "\n" + r"($0\%$ $\mathcal{P}$ viol., fallback)"),
]
y = np.arange(len(methods))[::-1]
h = 0.34

umi_vals = [float(df[(df.benchmark == "sionna_umi_16ep") & (df.method == m)].iloc[0].sum_rate_mean) for m, _ in methods]
syn_vals = [float(df[(df.benchmark == "synthetic_80ep") & (df.method == m)].iloc[0].sum_rate_mean) for m, _ in methods]

bars_u = ax2.barh(y + h / 2, umi_vals, height=h, color=OI["blue"], edgecolor=OI["black"], lw=0.6, label="Sionna UMi (16 ep)")
bars_s = ax2.barh(y - h / 2, syn_vals, height=h, color=OI["green"], edgecolor=OI["black"], lw=0.6, label="Synthetic (80 ep)")

for b in bars_u:
    w = b.get_width()
    ax2.text(w + 0.03, b.get_y() + b.get_height() / 2, f"{w:.3f}", va="center", ha="left", fontsize=8.8, color=OI["blue"], fontweight="bold")
for b in bars_s:
    w = b.get_width()
    ax2.text(w + 0.03, b.get_y() + b.get_height() / 2, f"{w:.3f}", va="center", ha="left", fontsize=8.8, color=OI["green"], fontweight="bold")

ax2.set_yticks(y)
ax2.set_yticklabels([lbl for _, lbl in methods], fontsize=8.8)
ax2.set_xlim(0.0, 2.42)
ax2.set_ylim(-0.60, 5.30)
ax2.set_xlabel(r"Mean private sum-rate (bits/s/Hz)")
ax2.set_title(r"(b) 5-Seed Safe-PPO vs. Verified", loc="left")
style_axes(ax2)
place_top_legend(fig, ncol=3, fontsize=9.0)

export_figure(
    fig, HERE, "fig6",
    overleaf_pdf=ROOT / "overleaf_package" / "fig6.pdf",
    source_csvs=[HERE / "plot_data.csv"],
    preset="ieee_journal",
    notes="2D UMi polytope slice showing Safe-PPO pc->0 violation and 5-seed sum-rate vs admissibility.",
)
