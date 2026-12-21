# R29 FeMoCo: coupled residual-normal cohorts

This research keeps the original fixed FeMoCo molecule, reference
Hamiltonian and chemical acceptance gates. No verifier or score rule
is changed. The raw R28 B69/C24 input digest is
`318a56a2f9f2f7c738f404fb7a58edd953453043ad008319d48af1934ae245d7`.
Its same-geometry physically polished antecedent passed E1
(0.019305439 Ha) and used 690.589M pre-rejection resources, but its
E2 **0.128571943 Ha** missed the **0.020 Ha** gate. The available
round cap is **691.621M**; the final cost target is **111.853M**.

## Early independent geometry checkpoint

Continue the R27 Gram/Cholesky implementation of exact single-group
variable projection, with a fallback to tall SVD. Use reverse
residual-affinity visitation, 115 permitted local L-BFGS iterations,
a continuous ±8-bin box before lattice trials, and three final whole
coefficient refits. The frozen control has the same block visits and
coefficient work but holds every word unchanged. The score comparison
uses decoded b7 words, never the continuous orbitals.

## Joint moving cohorts

Use groups of up to four rather than R28 pairs. For each fitted
group, let `P_i` be an orthonormal basis for its packed orbital
feature span, `X_i` its channel factors, and `R` the global molecular
residual. The part of channel residual action that cannot be changed
by merely refitting coefficients is

```text
N_i = X_i R (I - P_i^T P_i).
```

Normalize and measure `N_i N_j^T` between groups, combine it with
ordinary channel overlap and residual cross action, then construct
deterministic disjoint cohorts. High residual-normal action anchors
each cohort, and strong links pull in partners. The construction is
invariant under orthogonal rotation of any group's channels, as
verified by a synthetic known-answer test.

Inside each cohort, reuse the R28 Gram/Cholesky reduced feature bases
and alternate exact local PSD rank-C spectral solves for all active
blocks. The occasional finite-inner derivative error is checked
against longer coefficient fits and centered differences. The
approximate envelope derivative suggests continuous angle trajectories
only; it does not decide which words are accepted.

Round each trajectory into up to 24 exact integer candidates, including
a common wave, unequal group amplitudes, opposite signed modes, and
single-active/skip-one alternatives. A group partition is ranked by
predicted directional gain per absolute angle change. Every retained
integer candidate uses the true packed molecular objective after
coefficient fits; its accepted loss is independently rechecked in
the original coordinates. Both arms include the same opening/warm
coefficient budgets and three final whole-array refits. This tests
joint geometry against matched refitting, not superiority over equal
work with independent single groups, and does not claim a globally
optimal coefficient decomposition.

## Reproduction

Use the usual pinned FeMoCo paths, one BLAS/OMP/Rayon thread, and
the existing R18 low-rank, R21 decoder, R24 wide and multi-group,
R25 geometry, R26 profile, R27 profile and R28 profile helpers on
`PYTHONPATH`.

```sh
python test_cohort_profile.py
python "$R27_PROFILE/fast_profile.py" "$S14" "$R28_B69_C24_RAW" "$OUT/metric115" \
    --steps 115 --power .40 --span 8 --reverse --arms frozen metric
python "$R26_PROFILE/normalize_light.py" "$OUT/metric115/metric.npz" \
    "$OUT/metric115/receipt.json" metric "$OUT/metric115-phys"
python cohort_profile.py "$S14" "$OUT/metric115/metric.npz" "$OUT/cohort105" \
    --size 4 --mode normal --steps 105 --span 8 --inner-proposal 8 \
    --inner-accept 16 --sweeps 3
python "$R26_PROFILE/normalize_light.py" "$OUT/cohort105/cohort.npz" \
    "$OUT/cohort105/receipt.json" cohort "$OUT/cohort105-phys"
```

At the >2,048-address B69 layout, the unpartitioned compiler's static
estimate is **not** a substitute for oriented-page exact resources.
An independent physical E1/cost audit has to compile the actual
changed table; budget from a prior archive is not inherited.

## Early exact results

| Geometry | Exact E2 (Ha) | Relaxed fixed-span floor (Ha) |
|---|---:|---:|
| R28 B69/C24 input | 0.128571943 | 0.037332905 |
| Frozen words, matched final refits | 0.128444459 | 0.037332905 |
| Reverse 115-step profile | **0.117533469** | 0.033668561 |

The longer profile gives **8.49%** lower
E2 than matched frozen refitting and **8.59%**
lower E2 than the R28 input. The relaxed union floor improves but still
exceeds 0.020 Ha even before group rank constraints. This is a material
geometry gain, not a fully verified score.

Physical preparation holds E2 **0.117533469 Ha** and gives unpolished E1
0.101442008 Ha, effective normalization 53.150313513 and native gap
4.134227400 Ha. More than one-body polishing is needed: the floor alone
is still above the chemistry gate. Orthogonal decomposition on the
relaxed global feature span shows about 9.7% of the squared improvement
coming from the smaller outside-span component; most is reduced
residual within the span. Both constraints still matter.

[Metric profile and frozen comparator](metric115-receipt.json)
and [physical normalization](metric115-normalization.json).


The separate [physical replay](../metric/README.md) subsequently passed
E1 at **0.019584747 Ha**, preserved this E2, checked 491,520 emitted
ANGLE cases, and measured an under-rung **690.255M** pre-rejection
cost. That resource result belongs to the physically polished early
geometry only; it is not inherited by the following retraction.

## Full B69/C24 cohort stack

On the exact reverse profile seed (E2 0.117533469 Ha,
raw SHA `e0371bf41266152a7107dcaefa8ae999df6435de2682c5237065a754489a5d2d`), joint geometry gives
**0.112000377 Ha** versus **0.117176278 Ha** from
matched frozen refitting (**4.42%** lower).
This is **12.89%** lower than the
initial R28 B69/C24 seed. The stack visited eight four-group cohorts
and one singleton, tested 200 distinct integer offers, and changed
49,410 words. Every four-group cohort changed all four groups.
Common-amplitude versions of the coupled continuous geometry won each
block; no signed or unequal wave was promoted. The comparison does
not isolate the cohort affinity heuristic from the other search choices.

At the held FeMoCo block [14, 0, 24, 19], the production eight-pass
gradient differs 2.56%
in norm from the longer 20-pass variant. The normalized errors in two
finite difference directions are
1.493e-02 and
3.374e-04. This confirms that the
short inner gradient is a useful local proposal, not proof of an
exact stationary coefficient fit. All accepted b7 words have
independent packed-objective and unchanged decoded-kernel checks.

The relaxed union floor is **0.032903342 Ha**,
down from 0.033668561 Ha. About 4.3%
of the squared gain comes from shrinking the outside-span residual;
most improves the fit within the allowed span. The floor is still
above the 0.020 Ha E2 gate, so no complete chemistry or new official
score is claimed. The unpartitioned static price changed by only
3
T/pass, but only the partitioned emitted replay on this changed
table can establish actual resource cost.

[Full cohort result and matched frozen comparator](cohort105-receipt.json).

Physical preparation holds E2 **0.112000377 Ha** while setting
unpolished E1 **0.094396395 Ha**, effective normalization
**53.117849179** and native gap **4.137099692 Ha**. The preserved packed
Gram and one-body contraction drift by 1.08e−14 Ha and 6.29e−14 Ha,
respectively. The prepared archive SHA is
`a7a02643ea22fb663927791325eca77f74f2cd6ace364c839847740d5db9e4bb`.
This is the input to independent E1 polishing and emitted lookup;
no final physical budget or E1 pass is claimed by this prep receipt.

[Prepared cohort physical receipt](cohort105-normalization.json).
