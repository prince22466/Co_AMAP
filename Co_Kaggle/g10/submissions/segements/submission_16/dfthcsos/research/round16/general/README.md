# General dormant-branch completion for native FeMoCo b6 words

An ordered, rooted Givens chart can prove that a later rotation's source
has zero amplitude. The proof uses exact b6 residues: a multiple of
π leaves the child zero, and an odd multiple of π/2 leaves the parent
zero. All six bits of a later angle at a zero source are therefore
independent free variables for compilation. This generalizes the previous
completion, which required the top two angle bits to be pair-locked.
All live words and **all 76 original one-body words** are frozen, even if
a one-body gate is dormant. Padded lookup addresses and angle columns
stay zero.

## Method and exact guards

For each J7/J8 XOR delta, write one output bit as a short list of
64-bit masks, one per populated high-address window. All cases have a
fully padded, all-zero window. XORing with the mask's low-address-zero
value removes pure high-address terms; the all-zero window means pure
low-address terms also cannot affect the mixed signatures. These
normalized masks identify the same quotient as the mixed ANF transform.
Enumerating first independent output signatures in output-bit order,
the exact variable bill is the sum of ceil(rank/2) for the corresponding
matrices, above the layout's constant overhead.

Choose a new delta signature as another-output GF(2) linear combination
plus an independent pure-high constant per window. Anchor equalities at
the first fixed low address in each window to solve all locked constraints
exactly. Also try low-rank families formed by one or two of the current
window masks. Map the requested bits back to the two constituent angles;
try either endpoint first when both are writable. Accept a move only if
the exact total bill across the affected delta batches falls. Baselines
include native, zero-filled, and left/right-propagated inactive words;
native won the initialization comparison on all reported atlas arms.

The [synthetic oracle](synthetic-test.log) checks both feasible and
infeasible GF(2) instances and compares every attempted move's modeled
bill with the independent compiler. All FeMoCo outcomes below were
independently emitted, scored and tested on every padded selection input
with dirty output words, forward XOR and undo. Exact symbolic support
certifies invariant physical rotations; direct b6 word decoding
was cross-checked in float64 (max absolute drift at most 1.23e-16), and
official word-kernel molecular E2 matched exactly before/after. We do
not compute E1 or an official submission score.

## Atlas results

| Geometry | E2 before = after | J7/Q122 T/pass | J8/Q128 T/pass | Best projected cost at λeff=52 |
|---|---:|---:|---:|---:|
| Canonical forest | 3.561329177829 Ha | 1,254 → 1,103 | 1,179 → 1,053 | 104.548M (J8) |
| Four shared rotations | 3.124174182545 Ha | 1,399 → 1,221 | 1,323 → 1,183 | 109.454M (J7) |
| 29 shared rotations | 3.065087707992 Ha | 1,621 → 1,483 | 1,556 → 1,416 | 118.931M (J8) |

The four-rotation atlas reenters the hypothetical cost envelope in
both layouts after removing 178 or 140 T/pass without moving orbitals.
The 29-rotation atlas moves under both of these layouts' λ-floor
resource caps, but still misses the stricter λ=52 scenario caps. At its
best model point, J8 with 1,416 T/pass would require λeff ≤48.91;
we did not obtain a feasible chemistry fit at any λeff. None meets the
0.020 Ha E2 gate. The displayed canonical forest E2 uses its R15
construction fit (not the separate five-sweep matched refit, which
reports 3.128726705 Ha for the same physical words and weights fitted
under a different protocol). Therefore the table is a **within-row
resource and invariance comparison**, not a cross-row chemistry
comparison.

Every J7 circuit set passed 90,112 dirty/padding/undo applications,
every J8 set 81,920. Receipts:
[canonical](forest-receipt.json),
[four rotations](four-turn-receipt.json),
[29 rotations](rotated-receipt.json).

## Reproduce

Use the original hydrated FeMoCo FCIDUMP and the exact fixed inputs from
the [R15 atlas](../../round15/init/README.md), with the [R13 sixth-bit
imports](../../round13/sixbit/SIXTH_BIT_UNLOCK.md), and add
`round12/frontier` and this folder to the Python path. Use the
unmodified word evaluator and quotient circuit emitter.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
python test_native_completion.py
python native_completion.py "$R15_ATLAS/forest.npz" "$OUT/forest" --check
python native_completion.py "$R15_ATLAS4/rotated.npz" "$OUT/four-turn" --check
python native_completion.py "$R15_ATLAS/rotated.npz" "$OUT/rotated" --check
```

The emitted diagnostics are fixed-shape resource witnesses. Their
inactive words need not satisfy the old pair or layer-mask
parameterization; restore or recompute those parameterization constraints
before using them in a fitter that assumes the previous masks.

## Transfer to the best R15 compact checkpoint

On the exact [R15 atomic-ratio J8 winner](../../round15/pareto/README.md),
the same procedure preserved its 2.863324548551035 Ha E2 and cut
J8/Q128 from 1,218 to **1,200 T/pass**, lowering the λ=52 projection
from 111.086M to 110.373M (37 input T of remaining headroom). This
starts from the already paired-completed R15 winner. J7 on these
same J8-retargeted words is a distinct, uncompetitive checkpoint;
it improved 1,362→1,337 T/pass, not comparable to R15's separate
J7-retargeted result. Both emitted sets passed the full dirty lookup
checks. See [compact receipt](compact-receipt.json).

```sh
python native_completion.py "$R15_ATOMIC_RATIO_J8/diagnostic.npz" "$OUT/compact" --check
```
