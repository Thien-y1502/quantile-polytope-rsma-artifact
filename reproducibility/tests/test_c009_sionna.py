import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from c009_sionna import generate_umi_gains  # noqa: E402


def test_sionna_umi_adapter_returns_finite_user_gains():
    result = generate_umi_gains(seed=11, time_samples=4)
    assert result["spec_version"].startswith("3GPP TR 38.901")
    assert result["gain"].shape == (2, 4)
    assert np.isfinite(result["gain"]).all()
    assert (result["gain"] > 0).all()
