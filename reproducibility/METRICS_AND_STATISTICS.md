# Metrics and statistical plan

| Metric | Definition | Direction | Independent unit |
|---|---|---|---|
| certificate_violation | executed actions failing exact robust inequalities/actions | minimize | environment-seed |
| empirical_outage | outage events/transmissions | minimize | environment-seed |
| queue_backlog | time-average sum_i Q_i | minimize | trace-seed |
| delay_p99 | 99th percentile packet delay | minimize | trace-seed |
| delay_violation | packets over deadline/eligible packets | minimize | trace-seed |
| slice_utility | sum_i w_i U_i(throughput_i) | maximize | trace-seed |
| calibration_coverage | I{theta_t in Theta_t} | maximize | environment-block |
| fallback_rate | fallback actions/proposals | diagnostic | trace-seed |
| end_to_end_latency | proposal+quantile+verification+fallback wall time | minimize | trace-seed |
| optimality_gap | J(method)-J(exact DPP) | minimize | trace-seed |
| robustness_auc | area under performance-vs-shift curve | diagnostic | environment-seed |

Primary estimands use paired differences at the declared independent unit. Report effect sizes and 95% cluster/bootstrap confidence intervals. Correct multiplicity within each primary metric family using Holm; exploratory results are labeled. Time steps, mesh nodes and solver-grid rows are never treated as independent replicates. Final seed/repetition counts require pilot variance or power/precision justification before execution.
