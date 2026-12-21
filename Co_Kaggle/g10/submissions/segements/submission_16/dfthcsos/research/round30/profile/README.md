# R30 FeMoCo: six-group and overlapping global-span geometry

Fixed original FeMoCo chemistry only. The Hamiltonian, tree, b7 word
width, R33/B69/C24 shape, and acceptance gates are unchanged. The
pinned raw R29 cohort input has digest
`47b98bde340fb0a37f5af9329d070132917bd1f2f8e26bbf66f88186d91a3cec`,
E2 **0.112000377 Ha**, and relaxed union floor **0.032903342 Ha**.
The separately polished and rotated R29 antecedent passes E1 at
0.018825380 Ha and costs 673.139M before rejection; the E2 gate
**0.020 Ha** still fails. The round cost cap is **691.621M**;
eventual 30× target cost is **111.853M**.

## Stage A: genuinely joint six-group retraction

Extend the R29 joint reduced-C spectral fitting to cohorts of six,
with the residual-normal affinity computed on the held input.
Use 108 permitted local L-BFGS iterations and a continuous ±9-bin
box before lattice trials. Fit rank-C coefficients with all cohort
cross terms present, and compare common and unequal / signed b7 word
waves on the true task, not the continuous proposal objective.
Use the same cohort order and opening/warm/final spectral refit
budget in the no-geometry arm. This compares six-group motion against
matched coefficient refitting, not against an isolated equal-work
four-group arm.

## Stage B: cross-affinity overlaps and a global target guide

The R29 projection acts outside the span of an individual group.
Here form an orthonormal basis (Q) of the **entire** current packed
feature union, using QR with an SVD fallback if rank is poor, and hold
(P=QQ^T) fixed for the epoch. The missing global matrix component is
(S=T-PTP). Compare global residual-normal action
(X_i(T-G)(I-P)) across groups, combined with ordinary local affinity.
Construct six-group blocks that prefer crossings between Stage A
cohorts. Cover every group, revisit at most once, and, after the first
block, deliberately include at least one group already moved when
feasible. The same schedule is used for frozen geometry.

Within each cohort, optimize one ordinary angle trajectory for 53
permitted iterations, then compare two separate 25-iteration continuations
from exactly the same endpoint. One uses the true residual; the other
uses a proposal objective whose residual adds 1.25S.
Because the initial fitted rows lie within P, their response to S is
X_i S = X_i T(I-P), precisely the cross action missing from the union.
This emphasizes globally missing action, not merely directions another
current group can already represent. Keep the two trajectories as
distinct b7 candidate families, with at most 12 common and mixed
wave candidates per family. Their shared-plus-branches local iteration
budget is 103, with comparable aperture to Stage A. The
guide (S) is **not** used to fit final candidate weights, accept an
integer geometry change, or measure E2. Every retained candidate is
refitted against the true residual using unchanged chemistry and
independently checked in the full packed objective and decoded word
kernel. The frozen comparator gets the same visiting schedule, opening
and warm coefficient work, and three final whole-array refits.

The separately checked source tests compare the global projector
against a pseudoinverse oracle, verify channel-gauge invariance of the
affinity and repeat limits, and check true packed descent on an
accepted legal integer proposal.

## Reproduction

Use the usual pinned FeMoCo imports (R18 low-rank, R21 decoder, R24 wide
and multi-group, R25 geometry, R26 profile, R27 profile, R28 profile,
and R29 profile), and one thread for BLAS, OMP, and Rayon.

```sh
python test_overlap_span.py
python "$R29_PROFILE/cohort_profile.py" "$S14" "$R29_COHORT_RAW" "$OUT/six108" \
    --size 6 --mode normal --steps 108 --span 9 --inner-proposal 8 \
    --inner-accept 18 --sweeps 3
python "$R26_PROFILE/normalize_light.py" "$OUT/six108/cohort.npz" \
    "$OUT/six108/receipt.json" cohort "$OUT/six108-phys"
python overlap_span.py "$S14" "$OUT/six108/cohort.npz" "$OUT/six108/receipt.json" \
    "$OUT/overlap103" --size 6 --repeat 1 --steps 103 --span 9 --guide 1.25 \
    --inner-proposal 8 --inner-accept 18 --sweeps 3
python "$R26_PROFILE/normalize_light.py" "$OUT/overlap103/overlap.npz" \
    "$OUT/overlap103/receipt.json" overlap "$OUT/overlap103-phys"
```

At the >2,048-address B69 layout, the unpartitioned compiler static price
is **not** an estimate of the exact oriented-page physical bill. The
new physical table must be emitted and repriced after E1 qualification;
budget passed on a previous or frozen archive is not inherited.

## Stage A exact results

| Geometry | Exact E2 (Ha) | Relaxed fixed-span floor (Ha) |
|---|---:|---:|
| R29 B69/C24 input | 0.112000377 | 0.032903342 |
| Frozen words, matched coefficient work | 0.111773034 | 0.032903342 |
| Six-group profile | **0.108773925** | 0.032094596 |

The six-group stage reduces E2 by **2.68%**
versus matched refitting and **2.88%**
versus the source. It considered 162 distinct integer offers, changed
38,135 words, and changed every member of each of the five six-group
cohorts and the final three-group cohort. All retained waves were common
amplitudes of a jointly fitted trajectory. The real first-block short-vs-long
envelope derivative discrepancy was 1.73%
in norm; two centered-direction relative errors were
1.095e-02 and
4.776e-05. Proposals, not acceptance,
use that finite-inner gradient.

About 7.9% of the squared improvement over frozen comes from
the smaller outside-span component. The floor is still above 0.020 Ha.
The new table requires new oriented exact pricing; no complete score is
claimed here.

[Six-group and matched-frozen receipt](six108-receipt.json).


Physical prep of the six-group stage preserves E2 and gives unpolished
E1 **0.096942264 Ha**, effective normalization **53.068233976** and
native gap **4.118072075 Ha**. The preserved two-body Gram and one-body
contraction drift by 1.09e−14 Ha and 5.83e−14 Ha respectively.
The prepared archive SHA is
`87cd92d3a8bee54f2c0605c526bb003d084ef0d3842d410b0bd8274974234d10`.
This held unpolished E1 is not an E1 gate pass.

[Six-group physical prep](six108-normalization.json).

The separate [six-group physical replay](../root/six/decision.json)
passed E1 at **0.018842514 Ha**, held this E2, passed 491,520
isolated exact ANGLE cases, and established **673.722M** under-rung
pre-rejection cost after a lossless channel rotation. E2 still fails.
This does not certify any subsequent changed geometry.


## Stage B exact results

| Geometry | Exact E2 (Ha) | Relaxed fixed-span floor (Ha) |
|---|---:|---:|
| Stage A six-group input | 0.108773925 | 0.032094596 |
| Overlap schedule, locked words, matched refits | 0.108584503 | 0.032094596 |
| Overlap with exact true acceptance | **0.105445886** | 0.031076144 |

Overlap reduces E2 **2.89%** from matched
frozen and **5.85%** from the original
R29 input. Seven six-group windows covered all 33 groups and revisited nine,
never more than once. The stage tested 168 distinct integer offers
and changed 34,484 words across all visits. About 9.6%
of the squared gain comes from shrinking the outside-span residual;
both the remaining global floor and the actual grouped fit still miss
0.020 Ha E2.

**Negative result for the 1.25× guide.** The true-residual continuation
won all 7 local candidate comparisons. On the *same visited block
states*, the sum of best true squared-chemistry improvements was
0.000506152 Ha² for the native proposals and
0.000421924 Ha² for the outside-amplified proposals, a
16.64% reduction with the guide.
This is a stage-local paired comparison, not a fully propagated
guided-only counterfactual. Keep the cross-affinity overlap;
do not attribute its observed gain to the amplified guide or
treat the guide as a demonstrated improvement.

The computed initial global shadow norm is
0.032094595986 Ha (same as the frozen union floor within
1e−10 Ha). On the held spot check, the short-vs-long derivative
discrepancy was 0.87%
and the two centered-direction relative errors were
3.373e-03 and
8.582e-05.
The b7 candidates were accepted only from true chemistry; the physical
price and one-body gate require a separate qualification.

[Overlapping retraction and matched-frozen receipt](overlap103-receipt.json).

Single physical prep of the overlap output preserves E2 and yields
unpolished E1 **0.093122089 Ha**, effective normalization
**53.161264219**, and native gap **4.125797874 Ha**. The prepared chart
SHA is
`f03f9950a34a5617494fe56d6a611f053758b153fdde44a45cffcb2efc68ed43`.
No physical emitted-price result or final E1 pass is claimed by this
prep receipt.

[Overlap physical prep](overlap103-normalization.json).
