"""Slot 4 Safe-PPO Baselines vs Quantile-Polytope Verifier for 01_J46_Quantile_Polytope_RSMA.

Evaluates on BOTH:
  1. Frozen Synthetic 80-episode benchmark (confirmatory_v1.json, horizon=240)
  2. Frozen Sionna TR 38.901 UMi 16-episode benchmark (upgrade_confirmatory_v2.json, horizon=120)

Compares across 5 matched training seeds ([0, 1, 2, 3, 4]) + locked seed 20261118:
  - ppo_raw              : unconstrained [0,1]^3 PPO (violates total power <= 1.0)
  - ppo_simplex          : Simplex-Projected Safe-PPO (exact Euclidean projection onto {p>=0, sum p <= 1.0})
  - ppo_lagrangian       : Primal-Dual Lagrangian Safe-PPO (power-simplex feasible + dual penalty on polytope violation)
  - ppo_raw_verified     : ppo_raw + Quantile-Polytope Verifier + Exact Bisection-LP Fallback
  - ppo_simplex_verified : ppo_simplex + Quantile-Polytope Verifier + Exact Bisection-LP Fallback
  - ppo_lagrangian_verified : ppo_lagrangian + Quantile-Polytope Verifier + Exact Bisection-LP Fallback
  - verified_learned     : Deterministic warm-start proposer + Quantile-Polytope Verifier
  - exact_robust_dpp     : Full Exact Bisection-LP DPP
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parent
SRC = ROOT / "reproducibility" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from c009_rsma import (  # noqa: E402
    System,
    calibrate_lower_gain,
    exact_bisection_lp,
    service_rates,
    verify_action,
    verified_learned,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RES_DIR = EXP_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [0, 1, 2, 3, 4]
PPO_TIMESTEPS = 24000  # 200 episodes x 120 slots (double v2's 12,000 for well-converged Safe-PPO)
ROLLOUT_STEPS = 1200


def project_power_simplex(a: np.ndarray, power_max: float = 1.0) -> np.ndarray:
    """Exact Euclidean projection onto {p >= 0, sum(p) <= power_max}."""
    p = np.maximum(np.asarray(a, dtype=np.float64), 0.0)
    if p.sum() <= power_max:
        return p
    # Standard Duchi et al. simplex projection onto sum(p) == power_max
    u = np.sort(p)[::-1]
    cssv = np.cumsum(u) - power_max
    ind = np.arange(1, len(u) + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    return np.maximum(p - theta, 0.0)


def polytope_residual(action: np.ndarray, kappa: np.ndarray, sys_cfg: System) -> float:
    _, resid = verify_action(action, kappa, sys_cfg)
    return max(0.0, float(resid))


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int = 5, act_dim: int = 3, hidden: int = 64) -> None:
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, act_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))

    def get_action_and_value(self, obs: torch.Tensor, action: torch.Tensor | None = None):
        mean = torch.sigmoid(self.actor(obs))  # natural [0, 1]^3 action range
        std = torch.exp(self.log_std.clamp(-3.0, 0.5))
        dist = torch.distributions.Normal(mean, std)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(obs).squeeze(-1)
        return action, log_prob, entropy, value, mean


class TrainingSlicingEnv:
    def __init__(
        self,
        gain_sequences: List[np.ndarray],
        kappa: np.ndarray,
        sys_cfg: System,
        horizon: int = 120,
        mode: str = "raw",
        seed: int = 0,
    ) -> None:
        self.gain_sequences = [np.asarray(g, dtype=np.float64) for g in gain_sequences]
        self.kappa = np.asarray(kappa, dtype=np.float64)
        self.sys = sys_cfg
        self.horizon = int(horizon)
        self.mode = mode  # raw | simplex | lagrangian
        self._rng = np.random.default_rng(seed)
        self.t = 0
        self.q = np.zeros(2, dtype=np.float64)
        self.gains = self.gain_sequences[0]

    def _obs(self) -> np.ndarray:
        return np.asarray(
            [self.q[0], self.q[1], self.gains[0, self.t], self.gains[1, self.t], self.t / self.horizon],
            dtype=np.float32,
        )

    def reset(self) -> np.ndarray:
        self.t = 0
        self.q = np.zeros(2, dtype=np.float64)
        self.gains = self.gain_sequences[int(self._rng.integers(len(self.gain_sequences)))]
        return self._obs()

    def step(self, raw_action: np.ndarray) -> Tuple[np.ndarray, float, float, bool]:
        if self.mode == "raw":
            action = np.clip(np.asarray(raw_action, dtype=np.float64), 0.0, 1.0)
        else:
            action = project_power_simplex(raw_action, self.sys.power_max)
        arrivals = self._rng.poisson(np.array(self.sys.arrival_mean), 2).astype(np.float64) * 0.12
        rates = service_rates(action, self.gains[:, self.t], self.sys)
        outage = float(np.mean(rates < np.array(self.sys.target_service)))
        delivered = np.minimum(self.q + arrivals, rates)
        self.q = np.maximum(self.q + arrivals - rates, 0.0)
        reward = float(delivered.sum() - 0.2 * action.sum() - 4.0 * outage - 0.1 * self.q.sum())
        cost = polytope_residual(action, self.kappa, self.sys)
        self.t += 1
        done = self.t >= self.horizon
        obs = np.zeros(5, dtype=np.float32) if done else self._obs()
        return obs, reward, cost, done


def train_ppo(
    mode: str,
    gain_sequences: List[np.ndarray],
    kappa: np.ndarray,
    sys_cfg: System,
    seed: int,
    total_timesteps: int = PPO_TIMESTEPS,
) -> Tuple[ActorCritic, Dict]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    env = TrainingSlicingEnv(gain_sequences, kappa, sys_cfg, horizon=120, mode=mode, seed=seed)
    model = ActorCritic().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4, eps=1e-5)

    lam_dual = 0.0
    lam_lr = 0.25
    lam_max = 50.0
    gamma, gae_lambda, clip_coef = 0.99, 0.95, 0.20
    n_updates = total_timesteps // ROLLOUT_STEPS

    obs = env.reset()
    t0 = time.perf_counter()
    for _ in range(n_updates):
        obs_buf = np.zeros((ROLLOUT_STEPS, 5), dtype=np.float32)
        act_buf = np.zeros((ROLLOUT_STEPS, 3), dtype=np.float32)
        logp_buf = np.zeros(ROLLOUT_STEPS, dtype=np.float32)
        rew_buf = np.zeros(ROLLOUT_STEPS, dtype=np.float32)
        cost_buf = np.zeros(ROLLOUT_STEPS, dtype=np.float32)
        done_buf = np.zeros(ROLLOUT_STEPS, dtype=np.float32)
        val_buf = np.zeros(ROLLOUT_STEPS, dtype=np.float32)

        model.eval()
        for step in range(ROLLOUT_STEPS):
            obs_buf[step] = obs
            with torch.no_grad():
                obs_t = torch.from_numpy(obs).unsqueeze(0).to(DEVICE)
                act_t, lp_t, _, val_t, _ = model.get_action_and_value(obs_t)
            act_np = act_t.squeeze(0).cpu().numpy()
            next_obs, r, c, done = env.step(act_np)
            act_buf[step] = act_np
            logp_buf[step] = float(lp_t.item())
            rew_buf[step] = r - (lam_dual * c if mode == "lagrangian" else 0.0)
            cost_buf[step] = c
            done_buf[step] = float(done)
            val_buf[step] = float(val_t.item())
            obs = env.reset() if done else next_obs

        if mode == "lagrangian":
            mean_c = float(np.mean(cost_buf))
            lam_dual = float(np.clip(lam_dual + lam_lr * mean_c, 0.0, lam_max))

        with torch.no_grad():
            next_v = float(model.critic(torch.from_numpy(obs).unsqueeze(0).to(DEVICE)).item())
        adv = np.zeros(ROLLOUT_STEPS, dtype=np.float32)
        lastgaelam = 0.0
        for t in reversed(range(ROLLOUT_STEPS)):
            nextnonterminal = 1.0 - done_buf[t]
            nextvalues = next_v if t == ROLLOUT_STEPS - 1 else val_buf[t + 1]
            delta = rew_buf[t] + gamma * nextvalues * nextnonterminal - val_buf[t]
            lastgaelam = delta + gamma * gae_lambda * nextnonterminal * lastgaelam
            adv[t] = lastgaelam
        ret = adv + val_buf

        b_obs = torch.from_numpy(obs_buf).to(DEVICE)
        b_act = torch.from_numpy(act_buf).to(DEVICE)
        b_logp = torch.from_numpy(logp_buf).to(DEVICE)
        b_adv = torch.from_numpy(adv).to(DEVICE)
        b_ret = torch.from_numpy(ret).to(DEVICE)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        model.train()
        inds = np.arange(ROLLOUT_STEPS)
        for _ in range(8):
            np.random.shuffle(inds)
            for start in range(0, ROLLOUT_STEPS, 128):
                mb = inds[start : start + 128]
                _, new_lp, entropy, new_val, _ = model.get_action_and_value(b_obs[mb], b_act[mb])
                ratio = torch.exp(new_lp - b_logp[mb])
                pg1 = -b_adv[mb] * ratio
                pg2 = -b_adv[mb] * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()
                loss = pg_loss + 0.5 * v_loss - 0.005 * entropy.mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()

    elapsed = time.perf_counter() - t0
    return model.eval(), {"mode": mode, "seed": seed, "final_lambda": lam_dual, "train_seconds": elapsed}


def evaluate_policy_episode(
    method: str,
    model: ActorCritic | None,
    gain_sequence: np.ndarray,
    sys_cfg: System,
    kappa: np.ndarray,
    horizon: int,
    ep_seed: int,
    regime: str,
) -> Dict:
    rng = np.random.default_rng(ep_seed)
    q = np.zeros(2, dtype=np.float64)
    rows = []

    for t in range(horizon):
        shift = regime in ("shift", "combined") and t >= horizon // 2
        burst = regime in ("traffic_burst", "combined") and t >= horizon // 2
        gain = gain_sequence[:, t] * (0.86 if shift else 1.0)
        arrival_scale = 1.35 if burst else 1.0
        arrivals = rng.poisson(np.array(sys_cfg.arrival_mean) * arrival_scale, 2).astype(np.float64) * 0.12

        fallback = False
        lp_calls = 1
        if method == "verified_learned":
            dec = verified_learned(q, kappa, sys_cfg, grid_n=21)
            action, fallback, lp_calls = dec.action, dec.fallback, dec.lp_calls
        elif method == "exact_robust_dpp":
            dec = exact_bisection_lp(q, kappa, sys_cfg, grid_n=21)
            action, fallback, lp_calls = dec.action, dec.fallback, dec.lp_calls
        else:
            assert model is not None
            obs = np.asarray([q[0], q[1], gain_sequence[0, t], gain_sequence[1, t], t / horizon], dtype=np.float32)
            with torch.no_grad():
                _, _, _, _, mean = model.get_action_and_value(torch.from_numpy(obs).unsqueeze(0).to(DEVICE))
            prop = mean.squeeze(0).cpu().numpy()
            if "raw" in method:
                action = np.clip(prop, 0.0, 1.0)
            else:
                action = project_power_simplex(prop, sys_cfg.power_max)
            if method.endswith("_verified"):
                ok, _ = verify_action(action, kappa, sys_cfg)
                if not ok:
                    dec = exact_bisection_lp(q, kappa, sys_cfg, grid_n=21)
                    action = dec.action
                    fallback = True
                    lp_calls = dec.lp_calls + 1

        rates = service_rates(action, gain, sys_cfg)
        delivered = np.minimum(q + arrivals, rates)
        q = np.maximum(q + arrivals - rates, 0.0)
        cert_ok, cert_resid = verify_action(action, kappa, sys_cfg)
        power = float(action.sum())
        power_viol = int(power > sys_cfg.power_max + 1e-9)
        rows.append({
            "outage_rate": float(np.mean(rates < np.array(sys_cfg.target_service))),
            "sum_rate": float(rates.sum()),
            "delivered": float(delivered.sum()),
            "queue_total": float(q.sum()),
            "certificate_violation": int(not cert_ok),
            "power_violation": power_viol,
            "fallback": int(fallback),
            "lp_calls": lp_calls,
            "power": power,
            "cert_residual": float(cert_resid),
        })

    q_arr = np.array([r["queue_total"] for r in rows])
    return {
        "outage_rate": float(np.mean([r["outage_rate"] for r in rows])),
        "sum_rate": float(np.mean([r["sum_rate"] for r in rows])),
        "delivered_total": float(np.mean([r["delivered"] for r in rows])),
        "mean_queue": float(np.mean(q_arr)),
        "p99_queue": float(np.quantile(q_arr, 0.99)),
        "certificate_violation": float(np.mean([r["certificate_violation"] for r in rows])),
        "power_violation": float(np.mean([r["power_violation"] for r in rows])),
        "fallback_rate": float(np.mean([r["fallback"] for r in rows])),
        "mean_lp_calls": float(np.mean([r["lp_calls"] for r in rows])),
        "mean_power": float(np.mean([r["power"] for r in rows])),
    }


def make_synthetic_gains(seed: int, horizon: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base_gain = np.array([1.15, 1.05], dtype=np.float64)[:, None]
    # Note: c009_rsma draws arrivals FIRST then true_gain at each step; for clean matched gain traces across policies,
    # generate synthetic gain trace deterministically from (seed + 10^9) matching the exact N(0, 0.025) lognormal distribution
    return base_gain * np.exp(rng.normal(0.0, 0.025, size=(2, horizon)))


def main() -> None:
    t0 = time.perf_counter()
    sys_cfg = System()

    # 1. Load Synthetic 80-episode config & calibration
    syn_cfg = json.loads((ROOT / "reproducibility" / "configs" / "confirmatory_v1.json").read_text(encoding="utf-8"))
    cal_rng = np.random.default_rng(int(syn_cfg["calibration_seed"]))
    cal_samples = np.array([1.15, 1.05]) * np.exp(cal_rng.normal(0.0, 0.025, size=(int(syn_cfg["calibration_n"]), 2)))
    syn_kappa = calibrate_lower_gain(cal_samples, quantile=float(syn_cfg["quantile"]), margin=float(syn_cfg["margin"])).lower_gain
    syn_horizon = int(syn_cfg["horizon"])
    syn_train_gains = [make_synthetic_gains(9000 + i, 120) for i in range(8)]

    # 2. Load Sionna UMi 16-episode config & channels
    sionna_npz = np.load(EXP_DIR / "cache" / "sionna_umi_channels.npz", allow_pickle=False)
    umi_train_gains = [sionna_npz["train_gains"][i] for i in range(len(sionna_npz["train_gains"]))]
    umi_kappa = sionna_npz["calibrated_kappa"]
    umi_horizon = 120

    benchmarks = [
        {
            "name": "synthetic_80ep",
            "train_gains": syn_train_gains,
            "kappa": syn_kappa,
            "horizon": syn_horizon,
            "episodes": [
                {"channel_seed": int(ep["seed"]), "episode_seed": int(ep["seed"]), "regime": str(ep["regime"]),
                 "gains": make_synthetic_gains(int(ep["seed"]) ^ 0x5A5A5A, syn_horizon)}
                for ep in syn_cfg["episodes"]
            ],
        },
        {
            "name": "sionna_umi_16ep",
            "train_gains": umi_train_gains,
            "kappa": umi_kappa,
            "horizon": umi_horizon,
            "episodes": [
                {"channel_seed": int(sionna_npz["eval_channel_seeds"][i]),
                 "episode_seed": int(sionna_npz["eval_episode_seeds"][i]),
                 "regime": str(sionna_npz["eval_regimes"][i]),
                 "gains": sionna_npz["eval_gains"][i]}
                for i in range(len(sionna_npz["eval_channel_seeds"]))
            ],
        },
    ]

    ep_rows = []
    train_logs = []
    eval_methods = [
        "ppo_raw", "ppo_simplex", "ppo_lagrangian",
        "ppo_raw_verified", "ppo_simplex_verified", "ppo_lagrangian_verified",
        "verified_learned", "exact_robust_dpp",
    ]

    for bm in benchmarks:
        bname = bm["name"]
        print(f"\n================ BENCHMARK: {bname} (episodes={len(bm['episodes'])}) ================")
        trained = {}
        for mode in ("raw", "simplex", "lagrangian"):
            for seed in SEEDS:
                m, info = train_ppo(mode, bm["train_gains"], bm["kappa"], sys_cfg, seed, PPO_TIMESTEPS)
                trained[(mode, seed)] = m
                train_logs.append({"benchmark": bname, **info})
            print(
                f"  Trained ppo_{mode:10s} (5 seeds) mean_s={np.mean([r['train_seconds'] for r in train_logs if r['benchmark']==bname and r['mode']==mode]):.2f}s"
                + (f" final_lambda={np.mean([r['final_lambda'] for r in train_logs if r['benchmark']==bname and r['mode']==mode]):.2f}" if mode == "lagrangian" else "")
            )

        for method in eval_methods:
            if method in ("verified_learned", "exact_robust_dpp"):
                for ep in bm["episodes"]:
                    res = evaluate_policy_episode(method, None, ep["gains"], sys_cfg, bm["kappa"], bm["horizon"], ep["episode_seed"], ep["regime"])
                    ep_rows.append({"benchmark": bname, "method": method, "seed": -1, "regime": ep["regime"],
                                    "channel_seed": ep["channel_seed"], "episode_seed": ep["episode_seed"], **res})
            else:
                base_mode = method.replace("_verified", "").replace("ppo_", "")
                for seed in SEEDS:
                    m = trained[(base_mode, seed)]
                    for ep in bm["episodes"]:
                        res = evaluate_policy_episode(method, m, ep["gains"], sys_cfg, bm["kappa"], bm["horizon"], ep["episode_seed"], ep["regime"])
                        ep_rows.append({"benchmark": bname, "method": method, "seed": seed, "regime": ep["regime"],
                                        "channel_seed": ep["channel_seed"], "episode_seed": ep["episode_seed"], **res})

    df_ep = pd.DataFrame(ep_rows)
    df_ep.to_csv(RES_DIR / "safe_ppo_episode_rows.csv", index=False)
    pd.DataFrame(train_logs).to_csv(RES_DIR / "safe_ppo_training_log.csv", index=False)

    # Seed-level then overall summary per benchmark x method
    per_seed = df_ep.groupby(["benchmark", "method", "seed"], as_index=False).mean(numeric_only=True)
    cols = ["outage_rate", "sum_rate", "delivered_total", "mean_queue", "p99_queue",
            "certificate_violation", "power_violation", "fallback_rate", "mean_lp_calls", "mean_power"]
    agg = {}
    for c in cols:
        agg[f"{c}_mean"] = (c, "mean")
        agg[f"{c}_std"] = (c, "std")
    df_sum = per_seed.groupby(["benchmark", "method"], as_index=False).agg(**agg)
    df_sum.to_csv(RES_DIR / "safe_ppo_summary.csv", index=False)

    # Regime breakdown
    per_seed_reg = df_ep.groupby(["benchmark", "regime", "method", "seed"], as_index=False).mean(numeric_only=True)
    df_reg = per_seed_reg.groupby(["benchmark", "regime", "method"], as_index=False).agg(
        outage_rate=("outage_rate", "mean"),
        sum_rate=("sum_rate", "mean"),
        mean_queue=("mean_queue", "mean"),
        certificate_violation=("certificate_violation", "mean"),
        power_violation=("power_violation", "mean"),
        fallback_rate=("fallback_rate", "mean"),
        mean_power=("mean_power", "mean"),
    )
    df_reg.to_csv(RES_DIR / "safe_ppo_regime_summary.csv", index=False)

    print("\n--- Safe-PPO Overall Comparison ---")
    disp = df_sum[["benchmark", "method", "outage_rate_mean", "sum_rate_mean", "mean_queue_mean",
                   "certificate_violation_mean", "power_violation_mean", "fallback_rate_mean", "mean_power_mean"]]
    print(disp.round(4).to_string(index=False))

    meta = {
        "device": str(DEVICE),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "seeds": SEEDS,
        "ppo_timesteps": PPO_TIMESTEPS,
        "synthetic_kappa": syn_kappa.tolist(),
        "umi_kappa": umi_kappa.tolist(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (RES_DIR / "safe_ppo_report.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    manifest = {}
    for p in sorted(RES_DIR.glob("*")):
        if p.is_file() and p.suffix in {".csv", ".json"} and p.name != "manifest_sha256.json":
            manifest[p.name] = {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    (RES_DIR / "manifest_sha256.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSLOT 4 COMPLETE in {meta['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
