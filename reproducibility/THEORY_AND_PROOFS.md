# Formal theory dossier

## Dynamic slicing model

For slice/user queue \(i\),
\[
Q_i(t+1)=[Q_i(t)-\mu_i(a_t,h_t)]_+ + A_i(t),
\]
with virtual queues for outage/delay constraints. The rolling uncertainty set \(\Theta_t\) contains FNM shape/shadowing and residual-SIC parameters. It is adapted only to information available before action \(a_t\).

## Theorem T1 — exact FNM safe polytope (`INHERITED/ADAPTED; PROVED within model`)

For a fixed rate target with threshold \(\vartheta\), let \(\kappa\) be a conservative lower FNM gain quantile over \(\Theta_t\). The common/private outage conditions reduce to affine inequalities such as
\[
a_c-\vartheta_c\sum_j a_j\ge \vartheta_c/(\rho\kappa_c),
\]
\[
a_i-\vartheta_i\sum_{j\ne i}a_j-\vartheta_i\xi_i a_c
\ge\vartheta_i/(\rho\kappa_i),
\]
together with simplex and slice bounds. Thus feasibility for fixed target is an LP; monotone target feasibility supports bisection. Provenance is C006 and the supplied Lan Anh-lineage SINR/FNM model; this is not claimed as newly invented in C009.

## Theorem T2 — calibration-to-outage guarantee (`CONDITIONAL`)

If \(P(\theta_t\in\Theta_t\mid\mathcal F_{t-1})\ge1-\delta_t\), the quantile enclosure is numerically sound, and the verified action satisfies the robust polytope for every \(\theta\in\Theta_t\), then the conditional outage target holds except on the calibration/numerical failure event. Over a horizon, use an anytime-valid budget or report time-average violation; an uncorrected union bound over many slots is prohibited.

Exchangeability-free distribution-free coverage is **not** claimed. Rolling/block conformal validity requires the declared dependence/shift assumptions; detected out-of-regime shifts trigger conservative fallback.

## Theorem T3 — queue stability and utility gap (`PROVED`, conditional on standard DPP assumptions)

With quadratic Lyapunov function \(L(Q)=\frac12\sum_i Q_i^2\), bounded second moments and a Slater policy with slack \(\epsilon>0\), suppose the per-slot verified solver minimizes the drift-plus-penalty upper bound within additive error \(C\). Then the standard telescoping argument gives mean-rate stability, an \(O(V)\) backlog bound, and time-average utility gap at most \((B+C)/V\) from the feasible stationary benchmark. Exact constants depend on declared arrival/service bounds and must be instantiated before claim freeze.

The learned proposer affects \(C\) or runtime only; it cannot weaken feasibility because every proposed action is verified or replaced by the exact fallback.

## Theorem T4 — verifier/fallback preservation (`PROVED`, conditional)

If the verifier is sound and the fallback returns a feasible robust action whenever the safe polytope is nonempty, every executed action is feasible. Empty polytopes must be reported as service infeasibility/admission-control events, not hidden by clipping.

## Falsifiers and boundaries

- A learned method fails its central efficiency claim if end-to-end latency including verification and fallback is not lower than exact DPP.
- Safety fails if empirical violations exceed the preregistered calibration/numerical budget on held-out regimes.
- Queue claims are invalid when arrivals lie outside the certified capacity region.
- C006 static results are not C009 evidence; all dynamic results remain `NOT_TESTED`.
