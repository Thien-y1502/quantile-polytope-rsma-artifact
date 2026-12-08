"""Build all V2 Matplotlib figures (fig2..fig6) for 01_J46_Quantile_Polytope_RSMA.

Uses `_SHARED_Q1_STUDIO_V2/q1_figure_kit.py` (`preset='ieee_journal'`, STIXGeneral serif,
>= 9.0-9.5 pt printed fonts, Okabe-Ito palette, strict orthogonal `--|` callouts,
Type-42 PDF + live-<text> SVG + 600 DPI PNG + provenance.json).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REPRO = ROOT / "reproducibility" / "figure_data"
EXP_RES = ROOT / "experiments" / "results"
STUDIO = ROOT / "figures_studio"

SHARED_HEADER = '''from __future__ import annotations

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

from q1_figure_kit import OI, apply_style, style_axes, ortho_callout, export_figure  # noqa: E402

apply_style(preset="ieee_journal", base_font=10.0, title_font=10.4, tick_font=9.5, legend_font=9.0)
'''


def write_and_run(fid: str, script_body: str, caption: str, notes: str) -> None:
    fdir = STUDIO / fid
    fdir.mkdir(parents=True, exist_ok=True)
    # Remove any legacy duplicate plot.py so only canonical script.py remains
    legacy_plot = fdir / "plot.py"
    if legacy_plot.exists():
        legacy_plot.unlink()

    sp = fdir / "script.py"
    sp.write_text(SHARED_HEADER + "\n" + script_body, encoding="utf-8")
    (fdir / "caption_en.md").write_text(caption.strip() + "\n", encoding="utf-8")
    subprocess.run([sys.executable, str(sp)], check=True)
    print(f"Built {fid} successfully.")


def build_fig2() -> None:
    fdir = STUDIO / "fig2"
    fdir.mkdir(parents=True, exist_ok=True)
    tau_grid = np.linspace(0.10, 0.24, 80)
    rate_grid = np.log2(1.0 + tau_grid)
    k_grid = np.linspace(0.45, 1.15, 80)
    tau_c, tau_1, tau_2, xi_1, xi_2, P = 0.12, 0.16, 0.16, 0.10, 0.10, 1.0
    f_vals = (tau_c / k_grid) * (1.0 + xi_1 / k_grid + xi_2 / k_grid) + tau_1 / k_grid + tau_2 / k_grid
    m_vals = P - f_vals

    rows = []
    for t, r in zip(tau_grid, rate_grid):
        rows.append({"panel": "A_rate_threshold", "x": float(t), "y1": float(r), "y2": 0.22})
    for k, fv, mv in zip(k_grid, f_vals, m_vals):
        rows.append({"panel": "B_margin_sensitivity", "x": float(k), "y1": float(fv), "y2": float(mv)})
    pd.DataFrame(rows).to_csv(fdir / "plot_data.csv", index=False)

    body = r'''df = pd.read_csv(HERE / "plot_data.csv")
da = df[df.panel == "A_rate_threshold"]
db = df[df.panel == "B_margin_sensitivity"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.95), constrained_layout=True)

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

ortho_callout(
    ax1, r"Certificate floor:" + "\n" + r"$0.2141 < 0.22$",
    xy=(0.16, r_cert), xytext=(0.123, 0.275),
    color=OI["blue"], mode="hv", fontsize=9.0,
)
ortho_callout(
    ax1, r"Exact rate match:" + "\n" + r"$\tau_r = 0.1647$",
    xy=(tau_req, 0.22), xytext=(0.205, 0.268),
    color=OI["orange"], mode="vh", fontsize=9.0,
)

ax1.set_xlim(0.10, 0.24)
ax1.set_ylim(0.135, 0.320)
ax1.set_xlabel(r"Private SINR threshold $\tau$")
ax1.set_ylabel(r"Private rate (bits/s/Hz)")
ax1.set_title(r"(a) Certificate Threshold vs. Rate Target", loc="left")
style_axes(ax1)
ax1.legend(loc="lower right", fontsize=8.8)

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
ortho_callout(
    ax2, r"UMi $\kappa \approx 0.907$" + "\n" + r"$M = 0.485$",
    xy=(k_umi, m_umi), xytext=(0.70, 0.08),
    color=OI["green"], mode="hv", fontsize=9.0,
)

ax2.set_xlim(0.45, 1.15)
ax2.set_ylim(-0.24, 1.32)
ax2.set_xlabel(r"Symmetric lower-gain bound $\kappa_1 = \kappa_2$")
ax2.set_ylabel(r"Normalized power (units of $P$)")
ax2.set_title(r"(b) Polytope Margin & Vertex Requirement", loc="left")
style_axes(ax2)
ax2.legend(loc="upper right", fontsize=8.5)

export_figure(
    fig, HERE, "fig2",
    overleaf_pdf=ROOT / "overleaf_package" / "fig2.pdf",
    source_csvs=[HERE / "plot_data.csv"],
    preset="ieee_journal",
    notes="Theoretical rate-threshold gap and polytope feasibility margin sensitivity.",
)
'''
    write_and_run(
        "fig2", body,
        "Theoretical distinction between modeled SINR certification and target service rate across threshold and lower-gain ranges.",
        "fig2 rate gap and margin",
    )


def build_fig3() -> None:
    fdir = STUDIO / "fig3"
    fdir.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(REPRO / "synthetic_episodes.csv")
    u = pd.read_csv(REPRO / "upgrade_episodes.csv")

    s_agg = s.groupby(["method", "regime"], as_index=False).agg(
        mean_outage=("outage_rate", "mean"),
        sd_outage=("outage_rate", "std"),
        mean_viol=("certificate_violation", "mean"),
        n_ep=("outage_rate", "count"),
    )
    s_agg["stage"] = "synthetic_80ep"

    u_agg = u.groupby(["method", "regime"], as_index=False).agg(
        mean_outage=("outage_rate", "mean"),
        sd_outage=("outage_rate", "std"),
        mean_viol=("certificate_violation", "mean"),
        n_ep=("outage_rate", "count"),
    )
    u_agg["stage"] = "sionna_umi_16ep"
    pd.concat([s_agg, u_agg], ignore_index=True).to_csv(fdir / "plot_data.csv", index=False)

    body = r'''df = pd.read_csv(HERE / "plot_data.csv")
reg_order = ["nominal", "shift", "traffic_burst", "combined"]
reg_labels = ["Nominal", "Channel\nshift", "Traffic\nburst", "Combined"]
x = np.arange(4)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.05), constrained_layout=True)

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

ortho_callout(
    ax1, r"$0.3004$",
    xy=(3.0, 0.3004), xytext=(2.25, 0.255),
    color=OI["orange"], mode="vh", fontsize=9.2,
)
ortho_callout(
    ax1, r"$0.0271$",
    xy=(3.0, 0.0271), xytext=(2.25, 0.088),
    color=OI["gold"], mode="vh", fontsize=9.2,
)

ax1.set_xticks(x)
ax1.set_xticklabels(reg_labels)
ax1.set_ylim(-0.025, 0.39)
ax1.set_ylabel("Mean user-slot outage fraction")
ax1.set_title("(a) Synthetic Stage (80 Episodes)", loc="left")
style_axes(ax1)
ax1.legend(loc="upper left", fontsize=8.8)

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

ortho_callout(
    ax2, r"$0.1969$ (ref. &" + "\n" + r"gated PPO)",
    xy=(3.0, 0.1969), xytext=(2.02, 0.145),
    color=OI["orange"], mode="vh", fontsize=9.0,
)
ortho_callout(
    ax2, r"Raw PPO: $0$ outage via" + "\n" + r"$100\%$ invalid $P = 2.0$",
    xy=(1.5, 0.005), xytext=(1.05, 0.070),
    color=OI["purple"], mode="vh", fontsize=9.0,
)

ax2.set_xticks(x)
ax2.set_xticklabels(reg_labels)
ax2.set_ylim(-0.020, 0.295)
ax2.set_ylabel("Mean user-slot outage fraction")
ax2.set_title("(b) Sionna UMi Stage (16 Episodes)", loc="left")
style_axes(ax2)
ax2.legend(loc="upper left", fontsize=8.5)

export_figure(
    fig, HERE, "fig3",
    overleaf_pdf=ROOT / "overleaf_package" / "fig3.pdf",
    source_csvs=[HERE / "plot_data.csv"],
    preset="ieee_journal",
    notes="Synthetic 80-ep and Sionna UMi 16-ep outage comparisons.",
)
'''
    write_and_run(
        "fig3", body,
        "Mean user-slot outage fractions across nominal, channel-shift, traffic-burst, and combined regimes.",
        "fig3 outage across regimes",
    )


def build_fig4() -> None:
    fdir = STUDIO / "fig4"
    fdir.mkdir(parents=True, exist_ok=True)
    u = pd.read_csv(REPRO / "upgrade_episodes.csv")
    pvt = u.pivot(index=["channel_seed", "episode_seed", "regime"], columns="method", values="outage_rate").reset_index()
    pvt = pvt.sort_values("episode_seed").reset_index(drop=True)
    pvt["ep_idx"] = np.arange(len(pvt))
    pvt["paired_diff"] = pvt["exact_robust_dpp"] - pvt["verified_learned"]

    summary = u.groupby("method", as_index=False).agg(
        mean_viol=("certificate_violation", "mean"),
        mean_outage=("outage_rate", "mean"),
        mean_fallback=("fallback_rate", "mean"),
    )
    summary["row_type"] = "panelA_summary"
    pvt["row_type"] = "panelB_paired"
    pd.concat([summary, pvt], ignore_index=True).to_csv(fdir / "plot_data.csv", index=False)

    body = r'''df = pd.read_csv(HERE / "plot_data.csv")
da = df[df.row_type == "panelA_summary"]
db = df[df.row_type == "panelB_paired"].sort_values("ep_idx")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.05), constrained_layout=True)

# Panel (a): Certificate violation vs Outage
ax1.axvspan(0.04, 1.08, color=OI["purple"], alpha=0.08)
ax1.axvline(0.0, color=OI["slate"], lw=1.0, ls=":")
ax1.text(0.56, 0.118, r"Invalid-certificate zone ($\mathrm{viol.} > 0$)", fontsize=9.0, color=OI["purple"], ha="center", fontweight="bold")

pts = {
    "verified_learned": ("Verified warm start", OI["blue"], "o", (0.28, 0.015), "hv"),
    "exact_robust_dpp": ("Reduced-grid ref.", OI["orange"], "s", (0.34, 0.092), "hv"),
    "ppo_verified": ("PPO with verifier", OI["green"], "v", (0.34, 0.056), "hv"),
    "ppo_raw": ("PPO raw (invalid)", OI["purple"], "D", (0.68, 0.025), "vh"),
}
for m, (lab, col, mk, txt_xy, mode) in pts.items():
    row = da[da.method == m].iloc[0]
    xv, yv = float(row.mean_viol), float(row.mean_outage)
    xplot = xv + (0.018 if m == "ppo_verified" else 0.0)
    ax1.scatter([xplot], [yv], color=col, marker=mk, s=64, zorder=5, edgecolor=OI["black"], lw=0.75)
    ortho_callout(
        ax1, f"{lab}\n({xv:.0f}, {yv:.4f})",
        xy=(xplot, yv), xytext=txt_xy,
        color=col, mode=mode, fontsize=8.8,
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
ax2.legend(loc="upper right", fontsize=8.6)

export_figure(
    fig, HERE, "fig4",
    overleaf_pdf=ROOT / "overleaf_package" / "fig4.pdf",
    source_csvs=[HERE / "plot_data.csv"],
    preset="ieee_journal",
    notes="Admissibility vs outage and 16 paired UMi episode differences.",
)
'''
    write_and_run(
        "fig4", body,
        "Certificate admissibility versus rate outage and paired episode comparisons on 16 UMi channels.",
        "fig4 admissibility vs outage",
    )


def build_fig5() -> None:
    fdir = STUDIO / "fig5"
    fdir.mkdir(parents=True, exist_ok=True)
    u = pd.read_csv(REPRO / "upgrade_episodes.csv")
    agg = u.groupby("method", as_index=False).agg(
        mean_calls=("mean_lp_calls", "mean"),
        mean_queue=("mean_queue", "mean"),
        p99_queue=("p99_queue", "mean"),
        mean_outage=("outage_rate", "mean"),
        mean_viol=("certificate_violation", "mean"),
        mean_fallback=("fallback_rate", "mean"),
    )
    agg.to_csv(fdir / "plot_data.csv", index=False)

    body = r'''df = pd.read_csv(HERE / "plot_data.csv")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.05), constrained_layout=True)

# Panel (a): Counted calls per slot
order = ["verified_learned", "exact_robust_dpp", "ppo_raw", "ppo_verified"]
xlabels = ["Verified\nwarm start", "Reduced-grid\nref.", "PPO raw\n(invalid)", "PPO\nverified"]
cols = [OI["blue"], OI["orange"], OI["purple"], OI["green"]]
mks = ["o", "s", "D", "v"]
notes = ["1 verifier", "21 grid calls\n(1 algebraic)", "1 inference\n(breaches $P$)", "1 ver. +\n21 fallback"]

vals = [float(df[df.method == m].iloc[0].mean_calls) for m in order]
for idx, (v, col, mk, note) in enumerate(zip(vals, cols, mks, notes)):
    ax1.vlines(idx, 0, v, color=col, lw=3.2, alpha=0.80)
    ax1.scatter([idx], [v], color=col, marker=mk, s=60, zorder=5, edgecolor=OI["black"], lw=0.7)
    ax1.text(idx, v + 1.2, f"{v:.0f}\n({note})", ha="center", va="bottom", fontsize=8.8, color=OI["slate"])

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
    ortho_callout(
        ax2, f"{name} ($Q={xq:.1e}$)",
        xy=(xplot, yo), xytext=txt_xy,
        color=col, mode=mode, fontsize=8.6,
    )

ax2.text(
    0.000090, 0.122,
    "Light offered load:\n0.0216–0.0292 / slot\n$\\ll 0.22$ rate target",
    fontsize=8.6, color=OI["slate"], ha="center",
    bbox=dict(boxstyle="round,pad=0.24", fc="#F6F8FA", ec=OI["slate"], lw=0.8),
)

ax2.set_xlim(-0.00004, 0.00038)
ax2.set_ylim(-0.012, 0.152)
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
'''
    write_and_run(
        "fig5", body,
        "Instrumented code-path call counts and light-load fluid-queue behavior in the UMi evaluation.",
        "fig5 calls and queue",
    )


def build_fig6() -> None:
    fdir = STUDIO / "fig6"
    fdir.mkdir(parents=True, exist_ok=True)
    df_sum = pd.read_csv(EXP_RES / "safe_ppo_summary.csv")
    df_sum.to_csv(fdir / "plot_data.csv", index=False)

    body = r'''df = pd.read_csv(HERE / "plot_data.csv")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.30), gridspec_kw={"width_ratios": [1.0, 1.18]}, constrained_layout=True)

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

ortho_callout(
    ax1, r"Warm start" + "\n" + r"$g_{\mathrm{crit}} = 0.391$",
    xy=(pc_warm, p1_warm), xytext=(0.265, 0.430),
    color=OI["green"], mode="hv", fontsize=8.8,
)
ortho_callout(
    ax1, r"Ref. min vertex" + "\n" + r"$g_{\mathrm{crit}} = 0.873$",
    xy=(pc_min, p1_vertex), xytext=(0.265, 0.250),
    color=OI["orange"], mode="hv", fontsize=8.8,
)
ortho_callout(
    ax1, r"Simplex/Lag." + "\n" + r"$p_c \to 0$ (rej.)",
    xy=(0.005, 0.50), xytext=(0.072, 0.580),
    color=OI["purple"], mode="vh", fontsize=8.8,
)

ax1.set_xlim(-0.015, 0.39)
ax1.set_ylim(0.14, 0.94)
ax1.set_xlabel(r"Common-stream power $p_c$")
ax1.set_ylabel(r"Private-stream power $p_1$")
ax1.set_title(r"(a) Polytope Slice $\mathcal{P}(\kappa)$ (UMi)", loc="left")
style_axes(ax1)
ax1.legend(loc="upper right", fontsize=8.8)

# Panel (b): 5-Seed Safe-PPO vs Polytope-Verified Sum-Rate (Sionna UMi & Synthetic)
methods = [
    ("ppo_raw", r"PPO raw ($P{=}2.37$, viol. $P$ & $\mathcal{P}$)"),
    ("ppo_simplex", r"Simplex Safe-PPO ($0$ out., $100\%$ $\mathcal{P}$ viol.)"),
    ("ppo_lagrangian", r"Lagrangian Safe-PPO ($0$ out., $100\%$ $\mathcal{P}$ viol.)"),
    ("verified_learned", r"Verified warm start ($0\%$ $\mathcal{P}$ viol., $0$ UMi out.)"),
    ("ppo_simplex_verified", r"Safe-PPO + Gate ($0\%$ $\mathcal{P}$ viol., fallback)"),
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
ax2.set_title(r"(b) 5-Seed Safe-PPO vs. Verified Allocation", loc="left")
style_axes(ax2)
ax2.legend(loc="upper center", ncol=2, fontsize=8.6)

export_figure(
    fig, HERE, "fig6",
    overleaf_pdf=ROOT / "overleaf_package" / "fig6.pdf",
    source_csvs=[HERE / "plot_data.csv"],
    preset="ieee_journal",
    notes="2D UMi polytope slice showing Safe-PPO pc->0 violation and 5-seed sum-rate vs admissibility.",
)
'''
    write_and_run(
        "fig6", body,
        "Polytope geometry and 5-seed Safe-PPO comparison across Sionna UMi (16 episodes) and Synthetic (80 episodes).",
        "fig6 Safe-PPO and polytope slice",
    )


def main() -> None:
    build_fig2()
    build_fig3()
    build_fig4()
    build_fig5()
    build_fig6()
    print("ALL V2 MATPLOTLIB FIGURES (fig2..fig6) BUILT.")


if __name__ == "__main__":
    main()
