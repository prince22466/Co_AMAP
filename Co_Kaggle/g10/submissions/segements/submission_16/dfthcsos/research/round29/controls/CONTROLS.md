# R29 independent fixed-input resource controls

The source is R28 B69/C24 physical archive SHA-256
`fde9d8d87c6c102dbf0a77c73242588ac70b9c3bc770b91aed0eb0f063efcdcd`
([original exact resource and word receipt](../../round28/width/exact.json)).
There is no full official acceptance for this chart: E2 is about 0.129 Ha.

## Lossless orthogonal channel refinement

An orthogonal channel rotation preserves both the two-body Gram and the
native one-body contraction if the corresponding identity row is rotated
as well. The tested objective is the sum of squared column L1 norms of the
orbital coefficients augmented with their native identity row. We compare
five deterministic starts per group, including the existing chart, the
same-input three-extra-sweep Jacobi control, eigenbasis and physical QR.
We refine on the orthogonal group using a differentiable L1 approximation,
project the tangent gradient, and retract by the polar factor with
Armijo backtracking, decreasing the smoothing scale. Accept by exact L1
objective, not by the smooth surrogate. The additional Jacobi control is
a fixed-input reference, not an equal-runtime claim.

| Method | Two-body norm contribution | effective lambda | pre-rejection cost (M) |
|---|---:|---:|---:|
| Original | 333.687639 | 57.441148 | 690.589362 |
| Three exact Jacobi sweeps | 323.321447 | 56.567725 | 680.088581 |
| Orthogonal manifold / multi-start | 316.288583 | 55.967397 | **672.871109** |

This recovers **17.718M** or **2.57%** of fixed-input cost with E1, E2 and gap
unchanged to numerical tolerance. The maximum difference in the augmented
row Gram is $3.1\times10^{-14}$. All literal ANGLE words and the exact
already-audited lookup are identical, so there is no circuit re-encoding
gain claimed here. The unchanged word kernel recomputes all shown metrics.
Finite-difference and orthogonality known-answer tests are in the script.

```sh
python orthogonal_lcu.py "$R28_PHYSICAL" "$R28_EXACT_RECEIPT" "$OUT/lcu" --steps 60
```

[Measured coefficient and word receipt](lcu-r28-control.json).

## Lookup batch and address-partition tests

J5 remains the minimum T×Q among J=2–7 under the unchanged oriented
compiler on the exact same table. J4 uses fewer scored qubits (402 vs 409)
but raises forward Toffolis from 11,070 to 11,617 and increases total T×Q
from 12,022,555 to 12,256,578. All alternatives in this first sweep have
exact static planning prices; they are not emitted scores.

Secondly, with the upper-sheet flag and each of the 15 J5 control plans
fixed, test each one-wire exchange between the six low-bank and five
high-bank address bits. No one of the 450 swaps lowered the price or
peak width. The original winners re-emitted at 11,070 T/pass and passed
491,520 isolated dirty/padded XOR/undo checks. A separate forced
nonidentity fixture re-emits real crossings and confirms all 65,536
checks on its two synthetic batches. This rejects the tested one-swap
improvement, not arbitrary address or compiler redesign.

```sh
python oriented_pages.py "$R28_PHYSICAL" "$OUT/j-search" --J 2 3 4 5 6 7
python test_partition_wires.py
python partition_wires.py "$R28_PHYSICAL" "$OUT/cross" --emit
```

[Batch census](b69-batch-width.json) · [Crossing receipt](wire-partition-control.json) · [Nonidentity fixture](partition.tests.log)

A 12-sweep Jacobi reference reaches 677.258966M, with the same E1, E2 and gap.
The manifold result is still **4.388M** (0.65%) lower than this longer
fixed-input comparison. This is a trajectory comparison, not a wall-clock
speed claim. [Long Jacobi receipt](lcu-long-jacobi.json).
