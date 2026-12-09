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
reg_order = ["nominal", "shift", "traffic_burst", "combined"]
reg_labels = ["Nominal", "Channel\nshift", "Traffic\nburst", "Combined"]
x = np.arange(4)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.25), constrained_layout=True)

# Panel (a): Synthetic 80 episodes
ds = df[df.stage == "synthetic_80ep"]
syn_cfg = [
    ("verified_learned", "Verified warm start (0% viol.)", OI["blue"], "o", "-"),
    ("exact_robust_dpp", "Reduced-grid ref. (0% viol.)", OI["gold"], "s", "--"),
    ("nonrobust_dpp", "Point-quantile ref. (0% viol.)", OI["orange"], "^", "-."),
]
for m, lab, col, mk, ls in syn_cfg:
    sub = ds[ds.method == m].set_index("regime").reindex(reg_order)
    ax1.plot(x, sub.mean_outage.values, color=col, marker=mk, ls=ls, lw=2.0, ms=5.8, label=lab)

add_clean_lateral_callout(
    ax1, xy=(3.0, 0.3004), xytext=(2.10, 0.310),
    text=r"$0.3004$",
    color=OI["orange"], side="left", ha="center", shrinkB=5.0, fontsize=9.2,
)
add_clean_lateral_callout(
    ax1, xy=(3.0, 0.0271), xytext=(2.42, 0.072),
    text=r"$0.0271$",
    color=OI["gold"], side="left", ha="center", shrinkB=5.0, fontsize=9.2,
)

ax1.set_xticks(x)
ax1.set_xticklabels(reg_labels)
ax1.set_ylim(-0.025, 0.39)
ax1.set_ylabel("Mean user-slot outage fraction")
ax1.set_title("(a) Synthetic Stage (80 Episodes)", loc="left")
style_axes(ax1)

# Panel (b): Sionna UMi 16 episodes
du = df[df.stage == "sionna_umi_16ep"]
umi_cfg = [
    ("verified_learned", "Verified warm start (0% viol.)", OI["blue"], "o", "-", 0.0),
    ("exact_robust_dpp", "Reduced-grid ref. (0% viol.)", OI["orange"], "s", "--", 0.0),
    ("ppo_verified", "PPO + gate (100% fallback)", OI["green"], "v", ":", 0.0),
    ("ppo_raw", "PPO raw (100% cert. viol.)", OI["purple"], "D", (0, (1, 1.5)), 0.005),
]
for m, lab, col, mk, ls, yoff in umi_cfg:
    sub = du[du.method == m].set_index("regime").reindex(reg_order)
    ax2.plot(x, sub.mean_outage.values + yoff, color=col, marker=mk, ls=ls, lw=2.0, ms=5.5, label=lab)

add_clean_lateral_callout(
    ax2, xy=(3.0, 0.1969), xytext=(2.05, 0.230),
    text=r"$0.1969$ (ref. &" + "\n" + r"gated PPO)",
    color=OI["orange"], side="left", ha="center", shrinkB=5.0, fontsize=9.0,
)
add_clean_lateral_callout(
    ax2, xy=(2.0, 0.005), xytext=(0.65, 0.215),
    text=r"Raw PPO: $0$ outage via" + "\n" + r"$100\%$ invalid $P = 2.0$",
    color=OI["purple"], side="left", ha="center", shrinkB=5.0, fontsize=9.0,
)

ax2.set_xticks(x)
ax2.set_xticklabels(reg_labels)
ax2.set_ylim(-0.020, 0.285)
ax2.set_ylabel("Mean user-slot outage fraction")
ax2.set_title("(b) Sionna UMi Stage (16 Episodes)", loc="left")
style_axes(ax2)
place_top_legend(fig, ncol=3, fontsize=9.0)

export_figure(
    fig, HERE, "fig3",
    overleaf_pdf=ROOT / "overleaf_package" / "fig3.pdf",
    source_csvs=[HERE / "plot_data.csv"],
    preset="ieee_journal",
    notes="Synthetic 80-ep and Sionna UMi 16-ep outage comparisons.",
)
