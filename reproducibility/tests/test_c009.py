import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from c009_rsma import (  # noqa: E402
    System,
    calibrate_lower_gain,
    exact_bisection_lp,
    safe_constraints,
    service_rates,
    verify_action,
    verified_learned,
)


def test_calibration_is_conservative_and_finite():
    samples = np.array([[1.0, 0.9], [1.1, 1.0], [1.2, 1.1], [0.95, 0.85]])
    c = calibrate_lower_gain(samples, quantile=0.1, margin=0.08)
    assert np.all(np.isfinite(c.lower_gain))
    assert np.all(c.lower_gain <= np.quantile(samples, 0.1, axis=0))


def test_lp_action_is_verified_and_within_power_budget():
    syscfg = System()
    action = exact_bisection_lp(np.array([1.0, 0.7]), np.array([1.0, 0.95]), syscfg)
    ok, resid = verify_action(action.action, np.array([1.0, 0.95]), syscfg)
    assert action.verified and ok
    assert action.action.sum() <= syscfg.power_max + 1e-9
    assert resid <= 1e-9


def test_learned_proposal_has_safe_fallback_and_service_is_finite():
    syscfg = System()
    dec = verified_learned(np.array([0.8, 0.2]), np.array([1.0, 0.95]), syscfg)
    ok, _ = verify_action(dec.action, np.array([1.0, 0.95]), syscfg)
    assert ok and dec.verified
    rates = service_rates(dec.action, np.array([1.1, 0.9]), syscfg)
    assert np.all(np.isfinite(rates)) and np.all(rates >= 0)
