"""Sionna TR 38.901 channel adapter used by the C009 upgrade.

The adapter returns per-UT effective gains from a small UMi topology.  It does
not package Sionna or any downloaded scenario; the environment manifest pins
the external package and the generated gain CSV is the only derived artifact.
"""

from __future__ import annotations

import numpy as np
import torch


def generate_umi_gains(seed: int = 7, num_users: int = 2, time_samples: int = 32,
                       carrier_frequency: float = 3.5e9) -> dict:
    if num_users != 2:
        raise ValueError("C009 adapter currently fixes two private users")
    torch.manual_seed(int(seed))
    from sionna.phy.channel.tr38901 import PanelArray, UMi

    ut_array = PanelArray(1, 1, "single", "V", "omni", carrier_frequency, precision="single", device="cpu")
    bs_array = PanelArray(1, 1, "dual", "cross", "38.901", carrier_frequency,
                          num_rows=2, num_cols=2, precision="single", device="cpu")
    channel = UMi(carrier_frequency, "low", ut_array, bs_array, "uplink",
                  enable_pathloss=True, enable_shadow_fading=False,
                  precision="single", device="cpu", spec_version="19.2")
    ut_loc = torch.tensor([[[10.0, 0.0, 1.5], [20.0, 5.0, 1.5]]])
    bs_loc = torch.tensor([[[0.0, 0.0, 10.0]]])
    zeros_ut = torch.zeros((1, num_users, 3))
    zeros_bs = torch.zeros((1, 1, 3))
    channel.set_topology(ut_loc=ut_loc, bs_loc=bs_loc,
                         ut_orientations=zeros_ut, bs_orientations=zeros_bs,
                         ut_velocities=zeros_ut,
                         los=torch.tensor([[True, True]]),
                         in_state=torch.tensor([[False, False]]))
    h, _ = channel(time_samples, 15e3)
    # h: [batch, rx, rx_ant, tx, tx_ant, path, time].
    power = torch.mean(torch.abs(h) ** 2, dim=(1, 2, 4, 5))
    raw_gains = torch.sqrt(torch.clamp(power.squeeze(0).squeeze(0), min=1e-12)).detach().cpu().numpy()
    if raw_gains.ndim != 2 or raw_gains.shape[0] != num_users:
        raise RuntimeError(f"unexpected Sionna gain shape {raw_gains.shape}")
    # Sionna's static topology gives a block-fading reference.  A seeded AR(1)
    # multiplier provides a declared time-varying scheduling trace while the
    # absolute path gain remains available in ``raw_gain``.
    rng = np.random.default_rng(int(seed))
    fade = np.ones((num_users, time_samples), dtype=float)
    for t in range(1, time_samples):
        fade[:, t] = 0.96 * fade[:, t-1] + 0.04 * np.exp(rng.normal(0.0, 0.12, num_users))
    gains = raw_gains * fade / np.median(raw_gains, axis=1, keepdims=True)
    return {
        "seed": int(seed), "num_users": num_users, "time_samples": time_samples,
        "carrier_frequency_hz": carrier_frequency, "spec_version": "3GPP TR 38.901 v19.2 via Sionna 2.2.0",
        "raw_gain": raw_gains.astype(float),
        "gain": gains.astype(float), "gain_normalization": "per-user median raw Sionna gain",
        "mean_gain": gains.mean(axis=1).astype(float),
        "min_gain": gains.min(axis=1).astype(float),
        "max_gain": gains.max(axis=1).astype(float),
    }
