# C009 confirmatory result forensics

## v1 locked execution

The single-use lock contains 80 episodes and 57,600 slots across four regimes:
nominal, channel shift, traffic burst and combined shift. No seeds, margins,
baselines or metrics were changed after opening.

| Metric | Verified learning | Exact robust DPP | Nonrobust DPP |
|---|---:|---:|---:|
| Overall outage | 0.0000 | 0.0128 | 0.1984 |
| Shift-regime outage | 0.0000 | 0.0257 | 0.2319 |
| Certificate violation | 0.0000 | 0.0000 | 0.0000 |
| Fallback rate | 0.0000 | 0.0000 | 0.0000 |
| Mean LP/verifier calls | 1.0 | 21.0 | 21.0 |

The learned/exact latency-call ratio is **0.0476**. The independent SciPy LP
audit has maximum objective gap 0 and maximum action gap
\(2.78\times10^{-17}\). The nonrobust shift failure is the preregistered
negative control, not a post-hoc baseline removal.

## Scope limits

The benchmark uses a declared synthetic FNM/channel and traffic generator. The
warm start is deterministic and lightweight rather than a trained DRL policy.
Rolling coverage is conditional on the declared shift model; no universal
distribution-free conformal guarantee or physical 3GPP/DeepMIMO claim is made.
