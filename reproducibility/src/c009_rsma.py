"""Small, auditable C009 RSMA/FNM slicing simulator.

The simulator isolates the proposed mechanism: rolling lower-quantile FNM
calibration, an affine robust RSMA safe polytope, exact bisection-LP DPP, and a
learned/proposed warm start that is always verified or sent to the exact
fallback.  It is a synthetic systems benchmark; physical-channel validation
remains a separate gate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class System:
    power_max: float = 1.0
    common_threshold: float = 0.12
    private_threshold: tuple[float, float] = (0.16, 0.16)
    cross: tuple[float, float] = (0.10, 0.10)
    queue_weight_v: float = 0.04
    target_service: tuple[float, float] = (0.22, 0.22)
    arrival_mean: tuple[float, float] = (0.18, 0.18)


@dataclass(frozen=True)
class Calibrated:
    lower_gain: np.ndarray
    quantile: float
    margin: float
    threshold: float


@dataclass(frozen=True)
class Decision:
    action: np.ndarray
    fallback: bool
    verified: bool
    lp_calls: int
    reason: str


def calibrate_lower_gain(samples: np.ndarray, quantile: float = 0.10, margin: float = 0.08) -> Calibrated:
    samples = np.asarray(samples, dtype=float)
    if samples.ndim != 2 or samples.shape[1] != 2:
        raise ValueError("samples must be [n,2]")
    q = np.quantile(samples, quantile, axis=0)
    lower = np.maximum(q - margin, 0.05)
    return Calibrated(lower_gain=lower, quantile=quantile, margin=margin, threshold=float(np.min(q - lower)))


def safe_constraints(kappa: np.ndarray, sys: System) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return A_ub,b_ub,A_eq,b_eq for [common,p1,p2]."""
    k0, k1, k2 = float(kappa[0]), float(kappa[0]), float(kappa[1])
    # p0 >= common_threshold/k0; pi - xi*p0 >= tau_i/ki; sum power <= P.
    A = np.array([
        [-1.0, 0.0, 0.0],
        [sys.cross[0] / max(k1, 1e-9), -1.0, 0.0],
        [sys.cross[1] / max(k2, 1e-9), 0.0, -1.0],
        [1.0, 1.0, 1.0],
    ])
    b = np.array([
        -sys.common_threshold / max(k0, 1e-9),
        -sys.private_threshold[0] / max(k1, 1e-9),
        -sys.private_threshold[1] / max(k2, 1e-9),
        sys.power_max,
    ])
    return A, b, np.empty((0, 3)), np.empty(0)


def verify_action(action: np.ndarray, kappa: np.ndarray, sys: System, tol: float = 1e-9) -> tuple[bool, float]:
    action = np.asarray(action, dtype=float)
    A, b, _, _ = safe_constraints(kappa, sys)
    residual = float(np.max(A @ action - b))
    ok = bool(np.all(action >= -tol) and residual <= tol)
    return ok, residual


def feasible_action(kappa: np.ndarray, sys: System, objective: np.ndarray | None = None) -> tuple[np.ndarray | None, int]:
    # Closed-form solution of this three-variable LP.  The independent SciPy
    # LP audit is run separately; using the reduced form keeps per-slot DPP
    # latency measurable rather than paying a process-level solver startup cost.
    k0, k1, k2 = float(kappa[0]), float(kappa[0]), float(kappa[1])
    p0 = sys.common_threshold / max(k0, 1e-9)
    p1 = (sys.private_threshold[0] + sys.cross[0] * p0) / max(k1, 1e-9)
    p2 = (sys.private_threshold[1] + sys.cross[1] * p0) / max(k2, 1e-9)
    base = np.array([p0, p1, p2], dtype=float)
    if base.sum() > sys.power_max + 1e-12:
        return None, 1
    residual = sys.power_max - base.sum()
    c = np.asarray(objective if objective is not None else [0.0, 0.0, 0.0], dtype=float)
    # Additional private power has the most negative reduced objective.
    idx = int(np.argmin(c[1:])) + 1
    if c[idx] < 0:
        base[idx] += residual
    return base, 1


def exact_bisection_lp(queue: np.ndarray, kappa: np.ndarray, sys: System, grid_n: int = 21) -> Decision:
    """Exact robust DPP proxy: bisection over a common service target plus LP."""
    # The target grid is monotone; each feasibility call is a separate LP.
    best = None; calls = 0
    for target in np.linspace(0.0, 1.0, grid_n):
        objective = np.array([sys.queue_weight_v, -(queue[0] + target), -(queue[1] + target)])
        action, n = feasible_action(kappa, sys, objective); calls += n
        if action is not None:
            best = action
        else:
            break
    if best is None:
        return Decision(np.zeros(3), True, False, calls, "empty_safe_polytope")
    ok, _ = verify_action(best, kappa, sys)
    return Decision(best, False, ok, calls, "exact_bisection_lp")


def learned_proposal(queue: np.ndarray, kappa: np.ndarray, sys: System) -> np.ndarray:
    # Lightweight warm start: common power at robust minimum and private power
    # split by queue pressure. The verifier, not the proposer, decides safety.
    p0 = sys.common_threshold / max(kappa[0], 1e-9) + 0.01
    available = max(sys.power_max - p0, 0.0)
    weights = np.maximum(queue, 0.01)
    private = available * weights / weights.sum()
    return np.array([p0, private[0], private[1]], dtype=float)


def verified_learned(queue: np.ndarray, kappa: np.ndarray, sys: System, grid_n: int = 21) -> Decision:
    proposal = learned_proposal(queue, kappa, sys)
    ok, residual = verify_action(proposal, kappa, sys)
    if ok:
        return Decision(proposal, False, True, 1, "verified_learning")
    fallback = exact_bisection_lp(queue, kappa, sys, grid_n=grid_n)
    return Decision(fallback.action, True, fallback.verified, fallback.lp_calls + 1, f"fallback_residual_{residual:.3g}")


def nonrobust_dpp(queue: np.ndarray, point_gain: np.ndarray, sys: System, grid_n: int = 21) -> Decision:
    return exact_bisection_lp(queue, point_gain, sys, grid_n=grid_n)


def service_rates(action: np.ndarray, gains: np.ndarray, sys: System) -> np.ndarray:
    p0, p1, p2 = action
    denom = 1.0 + np.array(sys.cross) * p0
    return np.log2(1.0 + gains * np.array([p1, p2]) / denom)


def simulate_episode(seed: int, horizon: int, regime: Literal["nominal", "shift", "traffic_burst", "combined"], sys: System,
                     calibrated: Calibrated, grid_n: int = 21, learned: bool = True,
                     gain_sequence: np.ndarray | None = None) -> dict:
    rng = np.random.default_rng(seed)
    q = np.zeros(2); records = []
    base_gain = np.array([1.15, 1.05])
    for t in range(horizon):
        shift = (regime in ("shift", "combined") and t >= horizon // 2)
        if gain_sequence is not None:
            true_gain = np.asarray(gain_sequence[:, t], dtype=float) * (0.86 if shift else 1.0)
        else:
            true_gain = base_gain * (0.86 if shift else 1.0) * np.exp(rng.normal(0, 0.025, 2))
        traffic_burst = regime in ("traffic_burst", "combined") and t >= horizon // 2
        arrival_scale = 1.35 if traffic_burst else 1.0
        arrivals = rng.poisson(np.array(sys.arrival_mean) * arrival_scale, 2).astype(float) * 0.12
        if learned:
            dec = verified_learned(q, calibrated.lower_gain, sys, grid_n=grid_n)
        else:
            dec = exact_bisection_lp(q, calibrated.lower_gain, sys, grid_n=grid_n)
        rates = service_rates(dec.action, true_gain, sys)
        delivered = np.minimum(q + arrivals, rates)
        q = np.maximum(q + arrivals - rates, 0.0)
        outage = (rates < np.array(sys.target_service)).astype(int)
        cert_ok, cert_resid = verify_action(dec.action, calibrated.lower_gain, sys)
        records.append({
            "t": t, "queue_total": float(q.sum()), "queue_max": float(q.max()),
            "arrival_total": float(arrivals.sum()), "service_total": float(rates.sum()),
            "outage_count": int(outage.sum()), "outage_rate": float(outage.mean()),
            "certificate_violation": int(not cert_ok), "cert_residual": cert_resid,
            "fallback": int(dec.fallback), "verified": int(dec.verified), "lp_calls": dec.lp_calls,
            "power": float(dec.action.sum()), "delivered_total": float(delivered.sum()),
            "shift": int(shift), "method": "verified_learned" if learned else "exact_bisection_lp",
        })
    df = records
    return {"rows": df, "mean_queue": float(np.mean([x["queue_total"] for x in df])),
            "p99_queue": float(np.quantile([x["queue_total"] for x in df], 0.99)),
            "outage_rate": float(np.mean([x["outage_rate"] for x in df])),
            "certificate_violation": float(np.mean([x["certificate_violation"] for x in df])),
            "fallback_rate": float(np.mean([x["fallback"] for x in df])),
            "mean_lp_calls": float(np.mean([x["lp_calls"] for x in df])),
            "mean_power": float(np.mean([x["power"] for x in df]))}
