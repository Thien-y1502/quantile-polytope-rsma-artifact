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

from q1_figure_kit import OI, apply_style, style_axes, add_clean_lateral_callout, format_sci_tex, export_figure  # noqa: E402

apply_style(preset="ieee_journal", base_font=10.0, title_font=10.4, tick_font=9.5, legend_font=9.0)

df = pd.read_csv(HERE / "plot_data.csv")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.05), constrained_layout=True)

# Panel (a): Counted calls per slot
order = ["verified_learned", "exact_robust_dpp", "ppo_raw", "ppo_verified"]
xlabels = ["Verified\nwarm start", "Reduced-grid\nref.", "PPO raw\n(invalid)", "PPO\nverified"]
cols = [OI["blue"], OI["orange"], OI["purple"], OI["green"]]
mks = ["o", "s", "D", "v"]
notes = ["1 verifier", "21 grid calls; 1 alg.", "1 inference; breaches $P$", "1 ver. + 21 fallback"]

vals = [float(df[df.method == m].iloc[0].mean_calls) for m in order]
for idx, (v, col, mk, note) in enumerate(zip(vals, cols, mks, notes)):
    ax1.vlines(idx, 0, v, color=col, lw=3.2, alpha=0.80)
    ax1.scatter([idx], [v], color=col, marker=mk, s=60, zorder=5, edgecolor=OI["black"], lw=0.7)
    ax1.text(idx, v + 1.2, f"{v:.0f}\n({note})", ha="center", va="bottom", fontsize=8.6, color=OI["slate"])

ax1.set_xticks(range(4))
ax1.set_xticklabels(xlabels)
ax1.set_xlim(-0.55, 3.55)
ax1.set_ylim(0, 31.5)
ax1.set_ylabel("Instrumented calls per slot")
ax1.set_title("(a) Counted Calls per Slot (Not Wall Time)", loc="left")
style_axes(ax1)

# Panel (b): Light-load queue vs outage
cfg = {
    "verified_learned": ("Verified warm start", OI["blue"], "o", (0.00018, 0.008), "hv"),
    "exact_robust_dpp": ("Reduced-grid ref.", OI["orange"], "s", (0.00016, 0.095), "hv"),
    "ppo_raw": ("PPO raw (invalid)", OI["purple"], "D", (0.00018, 0.034), "hv"),
    "ppo_verified": ("PPO verified", OI["green"], "v", (0.00017, 0.062), "hv"),
}
for m, (name, col, mk, txt_xy, mode) in cfg.items():
    row = df[df.method == m].iloc[0]
    xq = float(row.mean_queue)
    yo = float(row.mean_outage)
    xplot = xq + (0.000010 if m in ("ppo_raw", "ppo_verified") else 0.0)
    ax2.scatter([xplot], [yo], color=col, marker=mk, s=64, zorder=5, edgecolor=OI["black"], lw=0.75)
    q_tex = format_sci_tex(xq, sig=1)[1:-1]
    add_clean_lateral_callout(
        ax2, xy=(xplot, yo), xytext=txt_xy,
        text=f"{name} ($Q = {q_tex}$)",
        color=col, side="right", ha="center", shrinkB=5.0, fontsize=9.0,
    )

ax2.text(
    0.000090, 0.155,
    "Light offered load:\n0.0216\u20130.0292 / slot\n$\\ll 0.22$ rate target",
    fontsize=8.6, color=OI["slate"], ha="center", va="top",
    bbox=dict(boxstyle="round,pad=0.24", fc="#F6F8FA", ec=OI["slate"], lw=0.8),
)

ax2.set_xlim(-0.00004, 0.00038)
ax2.set_ylim(-0.012, 0.178)
ax2.set_xlabel(r"Mean aggregate queue $Q_1 + Q_2$ (fluid units)")
ax2.set_ylabel("Mean user-slot outage fraction")
ax2.set_title("(b) Light-Load Queue vs. Outage (UMi)", loc="left")
style_axes(ax2)

export_figure(
    fig, HERE, "fig5",
    overleaf_pdf=ROOT / "overleaf_package" / "fig5.pdf",
    source_csvs=[HERE / "plot_data.csv"],
    preset="ieee_journal",
    notes="Instrumented solver call burden and light-load fluid-queue profile.",
)
