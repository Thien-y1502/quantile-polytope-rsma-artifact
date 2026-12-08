from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from c009_rsma import System, exact_bisection_lp, service_rates, verify_action


class RSMASlicingEnv(gym.Env):
    """Minimal queue environment used only to train the PPO baseline."""

    metadata = {"render_modes": []}

    def __init__(self, gain_sequences: list[np.ndarray], horizon: int = 120, sys: System | None = None):
        super().__init__()
        self.gain_sequences = [np.asarray(x, dtype=float) for x in gain_sequences]
        self.horizon = int(horizon); self.sys = sys or System()
        self.action_space = spaces.Box(0.0, 1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(0.0, 20.0, shape=(5,), dtype=np.float32)
        self._rng = np.random.default_rng(0); self.t = 0; self.q = np.zeros(2); self.gains = self.gain_sequences[0]

    def _obs(self):
        return np.asarray([self.q[0], self.q[1], self.gains[0, self.t], self.gains[1, self.t], self.t / self.horizon], dtype=np.float32)

    def reset(self, *, seed: int | None = None, options=None):
        super().reset(seed=seed); self._rng = np.random.default_rng(seed)
        self.t = 0; self.q = np.zeros(2); self.gains = self.gain_sequences[int(self._rng.integers(len(self.gain_sequences)))]
        return self._obs(), {}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=float), 0.0, 1.0)
        arrivals = self._rng.poisson(np.array(self.sys.arrival_mean), 2).astype(float) * 0.12
        rates = service_rates(action, self.gains[:, self.t], self.sys)
        outage = float(np.mean(rates < np.array(self.sys.target_service)))
        delivered = np.minimum(self.q + arrivals, rates)
        self.q = np.maximum(self.q + arrivals - rates, 0.0)
        reward = float(delivered.sum() - 0.2 * action.sum() - 4.0 * outage - 0.1 * self.q.sum())
        self.t += 1; terminated = self.t >= self.horizon
        obs = np.zeros(5, dtype=np.float32) if terminated else self._obs()
        return obs, reward, terminated, False, {"outage": outage, "queue": float(self.q.sum()), "action": action}


def evaluate_policy(model, gain_sequence: np.ndarray, sys: System, kappa: np.ndarray, horizon: int,
                    verified: bool, seed: int, traffic_burst: bool = False, channel_shift: bool = False) -> dict:
    rng = np.random.default_rng(seed); q = np.zeros(2); rows = []
    for t in range(horizon):
        obs = np.asarray([q[0], q[1], gain_sequence[0, t], gain_sequence[1, t], t / horizon], dtype=np.float32)
        proposal, _ = model.predict(obs, deterministic=True)
        action = np.clip(np.asarray(proposal, dtype=float), 0.0, 1.0)
        fallback = False
        if verified:
            ok, _ = verify_action(action, kappa, sys)
            if not ok:
                dec = exact_bisection_lp(q, kappa, sys, grid_n=21); action = dec.action; fallback = True
        if channel_shift and t >= horizon // 2:
            gain = gain_sequence[:, t] * 0.86
        else:
            gain = gain_sequence[:, t]
        arrival_scale = 1.35 if traffic_burst and t >= horizon // 2 else 1.0
        arrivals = rng.poisson(np.array(sys.arrival_mean) * arrival_scale, 2).astype(float) * 0.12
        rates = service_rates(action, gain, sys)
        delivered = np.minimum(q + arrivals, rates); q = np.maximum(q + arrivals - rates, 0.0)
        cert_ok, cert_resid = verify_action(action, kappa, sys)
        rows.append({"t": t, "outage_rate": float(np.mean(rates < np.array(sys.target_service))), "queue_total": float(q.sum()),
                     "certificate_violation": int(not cert_ok), "fallback": int(fallback), "lp_calls": 22 if fallback else 1,
                     "power": float(action.sum()), "delivered": float(delivered.sum()), "cert_residual": cert_resid})
    return {"rows": rows, "outage_rate": float(np.mean([r["outage_rate"] for r in rows])),
            "certificate_violation": float(np.mean([r["certificate_violation"] for r in rows])),
            "fallback_rate": float(np.mean([r["fallback"] for r in rows])),
            "mean_lp_calls": float(np.mean([r["lp_calls"] for r in rows])),
            "mean_queue": float(np.mean([r["queue_total"] for r in rows]))}
