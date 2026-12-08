# Algorithm specification (no implementation authorized)

Status: `UPGRADE_CONFIRMATORY_V2_EXECUTED; SIONNA_SCOPE_PASS; PHYSICAL_DATA_PENDING`.

1. Update rolling FNM/SIC uncertainty set and run shift detector using past-only channel blocks.
2. Build conservative FNM lower quantiles and the exact RSMA safe-action polytope.
3. Form physical and virtual queue weights in a drift-plus-penalty objective.
4. Ask a learned proposer for a warm start/action, then verify quantile, simplex, QoS and queue constraints.
5. If rejected, solve exact bisection-LP/DPP fallback; if the polytope is empty, trigger admission/degradation logic and record infeasibility.

The executable artifact implements the lower-quantile FNM calibration, affine
safe-polytope verifier, closed-form equivalent of the reduced LP, verified warm
start, exact fallback and queue simulator. All tolerances, information access
and fallback reasons are logged in the v1 result rows. No physical deployment
or trained-DRL claim is implied.

The v2 upgrade additionally executes a Sionna UMi/TR 38.901 v19.2 channel
adapter and a local SB3 PPO policy. `ppo_raw` is intentionally unsafe as a
negative control; `ppo_verified` routes the same actions through the certificate
and fallback. This is a controlled safety-first comparison, not a claim of
reproducing a specific published DRL policy. Measured-channel, licensed
traffic-trace, and DeepMIMO-scenario validation remain unexecuted.
