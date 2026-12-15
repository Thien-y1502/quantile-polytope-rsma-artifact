# Quantile-Polytope Action Verification for Two-User Rate-Splitting Power Allocation Under Channel and Traffic Shift

**Public Reproducibility Code, Benchmark Data, and Publication Figure Artifact (`v1.0.0`)**

Reproducibility code, Sionna UMi & synthetic channel benchmarks, 5-seed Safe-PPO & Euclidean polytope projection ablations, and V2 vector figure studio.

## Repository Structure

- `experiments/` — Executable simulation, statistical analysis, and verification scripts along with exact CSV/JSON result tables.
- `reproducibility/` — Archived baseline verification scripts and preserved benchmark data records (when applicable).
- `figures_studio/` — Standalone LaTeX/TikZ (`.tikz.tex`) and Python/Matplotlib (`script.py`, `q1_figure_kit.py`) figure generators with traceable `plot_data.csv`, `provenance.json`, PDF, SVG, and 600 DPI PNG outputs.
- `requirements.txt` — Python dependencies required to execute reproducibility and plotting scripts.
- `SHA256SUMS.txt` — Cryptographic integrity manifest for all archived files.
- `CITATION.cff` & `.zenodo.json` — Structured citation and Zenodo archival metadata.

## Quick CPU Start (scikit-learn / NumPy / SciPy — No PyTorch Required)

The original PyTorch Safe-PPO (`experiments/run_slot4_safe_ppo.py`) and Sionna scripts remain intact for provenance. For fast, zero-PyTorch CPU reproduction, run the companion `scikit-learn` (`MLPRegressor` + `HistGradientBoostingRegressor` warm-start & throughput-simplex policies wrapped with the exact affine quantile-polytope verifier and 21-point `scipy.optimize.linprog` fallback) directly on the archived Sionna TR 38.901 UMi channel traces:

```bash
pip install -r requirements_cpu.txt
py -3.12 run_sklearn_repro.py
```

All verified metrics and diagnostic plots are written to `outputs_cpu/` in under 10 seconds.

## License & Scope

Released under the [MIT License](LICENSE). This repository contains strictly the standalone academic code, benchmark data, and figure-generation pipelines required to reproduce the published manuscript results.
