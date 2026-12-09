from __future__ import annotations

import csv
import hashlib
import json
import pathlib
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize

ROOT = pathlib.Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "experiments"
RES_DIR = EXP_DIR / "results"
CONF_PATH = ROOT / "reproducibility" / "configs" / "confirmatory_v1.json"
NPZ_PATH = EXP_DIR / "cache" / "sionna_umi_channels.npz"
REPORT_PATH = RES_DIR / "safe_ppo_report.json"

sys.path.insert(0, str(ROOT / "reproducibility" / "src"))
sys.path.insert(0, str(EXP_DIR))

import c009_rsma as core  # noqa: E402
import run_slot4_safe_ppo as s4  # noqa: E402


class StaticActionModel(nn.Module):
    def __init__(self, action: np.ndarray) -> None:
        super().__init__()
        self.action = torch.tensor(action, dtype=torch.float32)

    def get_action_and_value(self, x: torch.Tensor):
        a = self.action.repeat(x.shape[0], 1)
        return a, None, None, None, a


def project_polytope_euclidean(
    cand: np.ndarray, kappa: np.ndarray, sys_cfg: core.System, warm_start: np.ndarray | None = None
) -> Tuple[np.ndarray, bool]:
    """Exact Euclidean projection argmin_{p in P(kappa)} ||p - cand||_2^2 via SLSQP."""
    A, b, _, _ = core.safe_constraints(kappa, sys_cfg)
    c = np.asarray(cand, dtype=float)
    x0 = np.asarray(warm_start if warm_start is not None else c, dtype=float)
    ok_init, _ = core.verify_action(x0, kappa, sys_cfg, tol=1e-9)
    if not ok_init:
        x0 = core.exact_bisection_lp(np.zeros(2), kappa, sys_cfg, grid_n=21).action

    cons = [{"type": "ineq", "fun": (lambda p, row=A[i], rhs=b[i]: float(rhs - row @ p))} for i in range(A.shape[0])]
    bounds = [(0.0, float(sys_cfg.power_max)) for _ in range(3)]
    res = minimize(
        lambda p: 0.5 * float(np.sum((p - c) ** 2)),
        x0,
        jac=lambda p: p - c,
        method="SLSQP",
        bounds=bounds,
        constraints=cons,
        options={"ftol": 1e-12, "maxiter": 200},
    )
    p_sol = np.clip(np.asarray(res.x, dtype=float), 0.0, float(sys_cfg.power_max))
    # Ensure action survives float32 neural output cast against tol=1e-9 verifier
    for alpha in (0.0, 1e-6, 1e-5, 1e-4):
        p_try = (1.0 - alpha) * p_sol + alpha * x0
        p32 = np.asarray(p_try, dtype=np.float32).astype(np.float64)
        ok, _ = core.verify_action(p32, kappa, sys_cfg, tol=1e-9)
        if ok:
            return p_try, False
    return x0, True


def main() -> None:
    t0 = time.perf_counter()
    s4.DEVICE = torch.device("cpu")
    sys_cfg = s4.System()
    rpt = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    kappa_umi = np.array(rpt["umi_kappa"], dtype=float)
    kappa_syn = np.array(rpt["synthetic_kappa"], dtype=float)
    conf = json.loads(CONF_PATH.read_text(encoding="utf-8"))
    npz = np.load(NPZ_PATH, allow_pickle=True)

    umi_gains = np.asarray(npz["eval_gains"], dtype=float)  # (16, 2, 120)
    umi_seeds = np.asarray(npz["eval_episode_seeds"], dtype=int)
    umi_regimes = [str(x) for x in npz["eval_regimes"]]

    syn_episodes = conf["episodes"]
    syn_horizon = int(conf["horizon"])

    policies = [
        ("exact_robust_dpp", "exact_robust_dpp", None),
        ("verified_learned", "verified_learned", None),
        ("euclidean_proj_boundary", "ppo_simplex_verified", np.array([0.0, 0.5, 0.5])),
        ("euclidean_proj_uniform", "ppo_simplex_verified", np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])),
    ]

    summary_rows: List[Dict] = []
    proj_points: Dict[str, Dict[str, List[float]]] = {"sionna_umi_16ep": {}, "synthetic_80ep": {}}

    for bench_name, kappa, ep_iter in [
        ("sionna_umi_16ep", kappa_umi, [(i, int(umi_seeds[i]), umi_regimes[i], umi_gains[i]) for i in range(umi_gains.shape[0])]),
        (
            "synthetic_80ep",
            kappa_syn,
            [
                (i, int(ep["seed"]), str(ep["regime"]), s4.make_synthetic_gains(int(ep["seed"]) ^ 0x5A5A5A, syn_horizon))
                for i, ep in enumerate(syn_episodes)
            ],
        ),
    ]:
        ws = s4.verified_learned(np.zeros(2), kappa, sys_cfg, grid_n=21).action
        for pname, eval_method, cand in policies:
            model = None
            if cand is not None:
                p_proj, _ = project_polytope_euclidean(cand, kappa, sys_cfg, warm_start=ws)
                proj_points[bench_name][pname] = p_proj.tolist()
                model = StaticActionModel(p_proj)

            ep_metrics: List[Dict] = []
            for idx, ep_seed, regime, gains in ep_iter:
                res = s4.evaluate_policy_episode(eval_method, model, gains, sys_cfg, kappa, gains.shape[1], ep_seed, regime)
                ep_metrics.append(res)

            summary_rows.append(
                {
                    "benchmark": bench_name,
                    "method": pname,
                    "n_episodes": len(ep_metrics),
                    "outage_rate_mean": float(np.mean([r["outage_rate"] for r in ep_metrics])),
                    "outage_rate_sd": float(np.std([r["outage_rate"] for r in ep_metrics], ddof=1)),
                    "sum_rate_mean": float(np.mean([r["sum_rate"] for r in ep_metrics])),
                    "mean_queue_mean": float(np.mean([r["mean_queue"] for r in ep_metrics])),
                    "p99_queue_mean": float(np.mean([r["p99_queue"] for r in ep_metrics])),
                    "certificate_violation_mean": float(np.mean([r["certificate_violation"] for r in ep_metrics])),
                    "power_violation_mean": float(np.mean([r["power_violation"] for r in ep_metrics])),
                    "fallback_rate_mean": float(np.mean([r["fallback_rate"] for r in ep_metrics])),
                }
            )

    orig_rows = {}
    with (RES_DIR / "safe_ppo_summary.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            orig_rows[(row["benchmark"], row["method"])] = float(row["outage_rate_mean"])

    for sr in summary_rows:
        key = (sr["benchmark"], sr["method"])
        if key in orig_rows:
            diff = abs(sr["outage_rate_mean"] - orig_rows[key])
            print(f"[REPRO CHECK] {key}: new={sr['outage_rate_mean']:.6f} orig={orig_rows[key]:.6f} diff={diff:.2e}")
            if diff > 1e-9:
                raise RuntimeError(f"Reproduction mismatch on {key}: diff={diff}")

    out_csv = RES_DIR / "polytope_projection_ablation.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    out_json = RES_DIR / "polytope_projection_ablation.json"
    out_json.write_text(
        json.dumps(
            {
                "umi_kappa": kappa_umi.tolist(),
                "synthetic_kappa": kappa_syn.tolist(),
                "projected_actions": proj_points,
                "summary": summary_rows,
                "elapsed_seconds": time.perf_counter() - t0,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    manifest_path = RES_DIR / "manifest_sha256.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for p in (out_csv, out_json):
        data = p.read_bytes()
        manifest[p.name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print("\n=== SUMMARY ===")
    for r in summary_rows:
        print(
            f"{r['benchmark']:15s} | {r['method']:25s} | outage={r['outage_rate_mean']:.6f} | sum_rate={r['sum_rate_mean']:.6f} | q={r['mean_queue_mean']:.6f} | fb={r['fallback_rate_mean']:.4f}"
        )
    print("Projected points:", json.dumps(proj_points, indent=2))


if __name__ == "__main__":
    main()
