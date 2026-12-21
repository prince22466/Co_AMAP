# R28 FeMoCo: coupled variable projection on fixed b7 geometry

This research keeps the original fixed FeMoCo molecule, reference
Hamiltonian and physical acceptance criteria. No score/verifier rules
are changed. The pinned R27 raw stack input has exact E2 **0.147566154 Ha**,
shape R33/B59/C28, and digest
`a24b55ba9d73ba0aa04ac5b3e0c0f5481fb75d5f81054bc5cbc61cfacbddeb73`.
The E2 gate is **0.020 Ha**. The round budget is **691.621M** while the
eventual 30× requirement is **111.853M**. No complete verification score
is claimed from chemically rejected archives.

## Early benchmark: longer legacy geometry profile

On the R27 seed, reverse the residual-affinity word-group order, use
115 permitted local L-BFGS iterations with a continuous ±8-bin box,
and finish with three exact coefficient-refit sweeps. The frozen
geometry control visits the same groups and receives the same refits.
The Cholesky Gram implementation from R27 gives the same objective and
gradient as the former tall-SVD implementation and falls back on poor
conditioning. It provides the exact shortlisted word-table objective;
no fixed-point timing or score gain is attributed to the algebraic
implementation alone.

## New joint geometry solver

For a pair of strongly coupled groups, write each packed feature chart
as `F_i=A_i P_i`, where `P_i P_i^T=I`. For a full-rank chart obtain
`A_i` from Cholesky of `F_i F_i^T`; use the thin SVD for poorly
conditioned or singular charts. Let `R` be the molecular residual with
the two selected channel Grams put back. The coefficient matrices can
be represented as `Z_i=W_i^T A_i` in the small reduced coordinates.
Given the other block, the exact best local positive rank-C block is
the positive spectral truncation of

```text
P_i R P_i^T - (Z_j P_j P_i^T)^T (Z_j P_j P_i^T).
```

Alternate these compressed spectral fits during each block geometry
evaluation. This evaluates the geometry against coupled fitted
coefficients rather than moving all angles with fixed weights.
At a stationary coefficient fit the envelope derivative is the
original chemistry gradient holding the fitted coefficients fixed;
the finite-inner optimizer uses this derivative as a **proposal**
gradient, not an acceptance proof. A held-block probe separately
checks it against centered differences and the longer coefficient fit.
The synthetic independent oracle checks both compression branches,
the analytic derivative in 12 directions at convergence, and strict
descent on a legal two-group integer offer.

The continuous two-group trajectory is only a source of candidates.
Evaluate up to 19 exact integer line/unequal-amplitude offers with
independent S or T movement represented by zero amplitude in the
other group. Each candidate gets a fitted opening plus warm
coefficient budget matching the no-move comparator, and acceptance
uses true full packed chemistry, independently rechecked after
selecting the best candidate. Use the same group visits, maximum 20
local coefficient fit passes and three final whole-array refits
in the fixed-geometry comparator. One block contains the leftover
unpaired group. No claim is made that the alternating inner rank
constrained problem yields the joint global minimum.

## Reproduction

Use the usual pinned FeMoCo input paths, one BLAS/OMP/Rayon thread,
and the existing R18 low-rank, R21 decoder, R24 wide and multi-group,
R25 geometry, R26 profile, and R27 profile helpers on `PYTHONPATH`.

```sh
python test_paired_profile.py
python "$R27_PROFILE/fast_profile.py" "$S14" "$R27_STACK_RAW" "$OUT/metric115" \
    --steps 115 --power .40 --span 8 --reverse --arms frozen metric
python "$R26_PROFILE/normalize_light.py" "$OUT/metric115/metric.npz" \
    "$OUT/metric115/receipt.json" metric "$OUT/metric115-phys"
python paired_profile.py "$S14" "$OUT/metric115/metric.npz" "$OUT/pairs90" \
    --steps 90 --span 8 --inner-proposal 6 --inner-accept 10 --sweeps 3
python "$R26_PROFILE/normalize_light.py" "$OUT/pairs90/paired.npz" \
    "$OUT/pairs90/receipt.json" paired "$OUT/pairs90-phys"
```

## Early exact results

| Geometry | Exact E2 (Ha) | Relaxed fixed-span floor (Ha) | Held ANGLE T/pass |
|---|---:|---:|---:|
| R27 input | 0.147566154 | 0.054086623 | 9,333 |
| Frozen words, matched final refits | 0.147414603 | 0.054086623 | 9,333 |
| Reverse 115-step profile | **0.141507531** | 0.051266347 | 9,335 |

The longer profile is **4.01%** lower than the matched frozen refit
and **4.11%** lower than the R27 input. The relaxed span floor still
misses the 0.020 Ha E2 gate even before the block rank restrictions.
The physical preparation preserves E2; it has unpolished E1
0.103993458 Ha, effective normalization 52.431455 and native gap
4.166301 Ha. Its static normalized ANGLE price is 9,328 T/pass,
25,635 total T, scored Q391, peak ANGLE Q120. The **525.535M**
pre-rejection score product is conditional.

[Metric profile and frozen comparator](metric115-receipt.json)
and [physical normalization](metric115-normalization.json).

## Whole B59 paired stack

On the exact reverse profile seed (E2 0.141507531 Ha,
raw SHA `e0c565bdd438928e5fe9e333660f4736b1de2874040f9f729e2bf7404c63aac4`), paired variable projection gives
**0.137046243 Ha** vs **0.141252377 Ha** matched frozen
(**2.98%** lower). It reduces E2
**7.13%** versus the round's original
R27 input. The sweep tested 311 distinct integer offers, changed
40,978 word entries, and selected a true simultaneous unequal
amplitude on one pair. This documents gain over matched coefficient
refits, not superiority over equal-budget single-group geometry.

The tested FeMoCo block [9, 14] had a finite-difference gradient
error of 1.82e-08 and
4.12e-08 on two directions relative
to the held gradient norm. The six- and twenty-pass derivative values
were identical at that sampled point. Other accepted groups need not
have converged globally at the short inner limit; the integer acceptance
was independently checked directly in the original packed objective.

The held circuit bill moved from 9,335
to 9,341 T/pass, and the relaxed union
floor fell to **0.049516669 Ha**. It still cannot pass
the 0.020 Ha E2 gate on this fixed feature span.

Physical prep holds E2 **0.137046243 Ha** with unpolished E1
0.098159704 Ha, effective normalization 52.233849 and gap 4.131860 Ha.
Static normalized pricing is 9,332 T/pass (25,643 total T, scored Q391,
peak ANGLE Q120) and **523.718M** conditional pre-rejection cost.
Independent E1 polish and emitted lookup validation are separate stages.

[Whole B59 paired stack](pairs90-receipt.json) and
[physical normalization](pairs90-normalization.json).

## Bounded transfer to the certified B63 geometry

The separate B63 starting artifact has SHA
`8f2030576c5cf4323c52780f1c0aac7f8d2078fdd30913b66373d059c8a7ef06`, E1 **0.017054315 Ha**, E2
**0.135822183 Ha**, 491,520 emitted exact checks, and
**629.146M** measured pre-rejection cost. This is the starting artifact's
certificate only and does not apply to a changed word table.

The reduced-gradient strength selected four coupled blocks:
[[5, 17], [9, 14], [2, 11], [4, 13]]. On the same seed and rank-C coefficient work, the paired
move yields **0.134743212 Ha** against **0.135622155 Ha**
frozen (**0.65%** lower), using 76
integer offers and changing 9,135 word entries. The fixed-span
floor moved from **0.045732974** to
**0.045750088 Ha**: a slight deterioration of the
relaxation despite improving the actual grouped fit. Paired fitting can
reduce local error without expanding the meaningful global feature
span. The new table is word-level research only; it was not normalized,
E1-polished, nor repriced with the partitioned B63 lookup. The baseline
compiler estimates in its receipt are not that exact emitted price.
This narrower probe is not the round's strongest chemical checkpoint.

```sh
python paired_profile.py "$S14" "$B63_CERTIFIED_START" "$OUT/b63-bounded" \
    --steps 100 --span 8 --inner-proposal 10 --inner-accept 16 \
    --sweeps 3 --limit 4 --strongest
```

[Bounded B63 transfer and comparator](b63-bounded-receipt.json).
