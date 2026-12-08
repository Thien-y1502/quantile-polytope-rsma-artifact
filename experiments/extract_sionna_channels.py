"""Extract deterministic Sionna 2.2.0 TR 38.901 UMi channel traces on CPU for Slot 4."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parent
SRC = ROOT / "reproducibility" / "src"
sys.path.insert(0, str(SRC))

from c009_sionna import generate_umi_gains  # noqa: E402
from c009_rsma import calibrate_lower_gain  # noqa: E402


def main() -> None:
    cfg = json.loads((ROOT / "reproducibility" / "configs" / "upgrade_confirmatory_v2.json").read_text(encoding="utf-8"))
    horizon = int(cfg["horizon"])
    train_seeds = [int(s) for s in cfg["train_channel_seeds"]]
    eval_eps = cfg["evaluation_episodes"]

    cache_dir = EXP_DIR / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    train_gains = []
    for s in train_seeds:
        res = generate_umi_gains(seed=s, num_users=2, time_samples=horizon)
        train_gains.append(res["gain"])
    train_gains_arr = np.stack(train_gains, axis=0)  # [4, 2, 120]

    # Calibrate kappa exactly from Sionna training channels (quantile=0.1, margin=0.08)
    cal_samples = np.concatenate([g.T for g in train_gains], axis=0)  # [480, 2]
    cal = calibrate_lower_gain(cal_samples, quantile=float(cfg["calibration_quantile"]), margin=float(cfg["calibration_margin"]))

    eval_gains = []
    eval_cseeds = []
    eval_eseeds = []
    eval_regimes = []
    for ep in eval_eps:
        cs = int(ep["channel_seed"])
        res = generate_umi_gains(seed=cs, num_users=2, time_samples=horizon)
        eval_gains.append(res["gain"])
        eval_cseeds.append(cs)
        eval_eseeds.append(int(ep["episode_seed"]))
        eval_regimes.append(str(ep["regime"]))

    out_npz = cache_dir / "sionna_umi_channels.npz"
    np.savez_compressed(
        out_npz,
        train_seeds=np.array(train_seeds, dtype=np.int64),
        train_gains=train_gains_arr.astype(np.float64),
        calibrated_kappa=cal.lower_gain.astype(np.float64),
        eval_channel_seeds=np.array(eval_cseeds, dtype=np.int64),
        eval_episode_seeds=np.array(eval_eseeds, dtype=np.int64),
        eval_regimes=np.array(eval_regimes),
        eval_gains=np.stack(eval_gains, axis=0).astype(np.float64),
    )
    print("Saved Sionna UMi channels:", out_npz)
    print("Calibrated kappa:", cal.lower_gain.tolist())


if __name__ == "__main__":
    main()
