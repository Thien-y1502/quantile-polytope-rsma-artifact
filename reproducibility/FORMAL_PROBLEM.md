# Formal problem

**Question.** Can RSMA RAN slicing remain queue-stable and outage-safe under FNM parameter and traffic shift when learning is restricted to proposing actions that an exact quantile-polytope verifier can accept or replace?

**Obstruction.** Existing RSMA slicing DRL lacks hard FNM outage certificates; generic distribution-shift learning lacks the exact RSMA/FNM feasible polytope; static C006 allocation lacks queue dynamics and traffic guarantees.

**Decision object.** A rolling calibrated FNM/SIC uncertainty set Theta_t, exact lower-quantile safe-action polytope, physical/virtual slice queues and drift-plus-penalty controller with verified learned warm starts.

**Mechanism.** Convert Theta_t into worst-case FNM quantiles; solve/verify an affine per-slot RSMA action; use DPP for mean-rate stability; reject learned proposals that fail primal/quantile checks and fall back to the exact bisection-LP action.

**Required outcome.** Learning may reduce end-to-end latency only if verification plus fallback is included; safety and queue claims derive from the verifier and DPP assumptions, not the neural policy.

All domains, information sets and uncertainty sets must be fixed before final testing.
