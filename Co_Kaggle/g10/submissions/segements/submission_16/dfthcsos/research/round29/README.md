# Round 29: reprofile four groups together; preserve chemistry while lowering the bill

**New joint diagnostic, not a new official score.** The R33/B69/C24 b7
four-group fit reaches **E2 0.112000377 Ha**, **12.89%
below R28**. E1 is **0.018825380 Ha** and passes. The exact emitted
table passes **491,520** isolated dirty/padding/XOR/undo checks,
with **11,119 T/pass, 29,493 total T,
ANGLE peak Q122, scored Q409**. An independent
orthogonal channel change leaves every ANGLE word, the two-body Gram,
one-body contraction and gap untouched. The unchanged word kernel gives
effective normalization **55.803642440** and arithmetic cost
**673.139082M** (**4.985002× pre-rejection only**, 2.67%
below the 691.621M rung). The E2 gate remains **0.020 Ha**. The official
verified best stays **1.851791×**, round target **4.851791×**, final target **30×**.

[Exact physical cohort audit](cohort/README.md) ·
[Emitted lookup and word receipt](cohort/exact.json) ·
[Lossless post-polish channel refinement](cohort/rotation.json)

## Matched positive evidence

- **Metric direction first:** at the same width, exact E2 **0.117533469**
  versus **0.128444459 Ha** matched frozen. Independently polished E1
  passes at **0.019584747**, with post-rotation **673.374529M**. This
  isolates the first geometry gain within the same address budget.
- **Then move up to four groups together:** exact E2 **0.112000377**
  versus **0.117176278 Ha** matched frozen, a further **4.42%**. The
  real derivative probe showed a 2.56% finite-inner gradient discrepancy;
  these gradients produce proposals only. The accepted integer proposals
  were rechecked against exact chemistry, and all eight four-group blocks
  moved every member. The exact E1/ANGLE audit above is an independent step.
- **Keep the cost margin:** on frozen R28 words the manifold rotation
  drops arithmetic cost **690.589M → 672.871M**, at unchanged chemistry.
  The longer 12-sweep Jacobi reference reaches 677.259M; the manifold
  result still improves it, without a wall-time claim. The same method
  saves ~16.98M on the new exact cohort. This buys margin, not E2 accuracy.

[Profile, frozen fits and exact candidate receipts](profile/README.md) ·
[First physical metric audit](metric/README.md) · [Normalization comparison](controls/CONTROLS.md)

## B64 independent fallback geometry

The best B64 quantization-aware projective reconstruction reached
**E2 0.128928387 Ha**, versus **0.131114773 Ha** in the matched refit and
0.134009252 Ha at the R28 B64 start. Exact subset comparison accepts an
integer mask only after physical decoded reassessment. Its separate E1
pass is **0.017769703 Ha**. All **491,520** lookup checks pass,
and measured pre-rejection cost is **677.856903M**. This branch is a
robust independent positive control, not the R29 joint winner; its E2
also fails. [B64 code, controls and resource audit](fresh/README.md).

## Useful negatives and scope

- **Fixed-group obstruction remains:** R29 cohort's union floor falls from
  R28's 0.037333 to **0.032903 Ha**; the distinct group-cut lower bound drops
  0.059912→**0.052068 Ha**. Its numerical extension quota is 45 new ideal
  directions; 44 is still above the gate. These bounds pertain to fixed
  geometries, not to redesigned groups.
- **Lookup:** under the same words, J5 is better than tested J2–J7
  alternatives. None of the 450 one-wire low/high exchanges beat that
  plan. Nonidentity synthetic crossings passed exact checks. Do not spend
  the next round retuning this small compiler neighborhood.
- **Cheaper shapes are hypotheses:** held-resource scenario puts
  R36/B64/C22 below the B69 workspace cliff at the same 792 channels.
  R30/B76/C26 looked similarly priced, but redistributing the existing
  rows to that shape gave E2 **0.163023** (random) or **0.167364**
  (coupling-ranked), versus **0.117323** for its matched original
  repartition-free refit. It needs a newly trained cohort.
- **Compact alternate:** reusable Walsh islands cut exact lookup price
  **2,909→2,303 T/pass** with all 81,920 checks on each arm, but E2 worsens
  from **3.264 to 3.643 Ha** versus matched plain pursuit. Reject that
  codebook and the tested resource layout rather than scaling it unchanged.

[Structural witness receipts](controls/BOUNDS.md) ·
[Shape scenario and regrouping control](controls/SHAPE.md) ·
[Compact rebuild](compact/README.md).

Pinned previous head: `23408b224ae46353b1b2e96ee6cefe2c19ea75c4`.
The original FeMoCo data, symmetry, scoring gates and accepted S14 reference
remain unchanged. No altered verifier, full acceptance claim for known
failing chemistry, or competition submission.
