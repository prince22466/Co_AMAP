# Round 30: resource-feasible dense shared Givens programs, rejected chemistry

Fixed original FeMoCo, unmodified verifier, R16×B32×C20 at b5.
Submission 14 target input SHA-256
`14d5cc25eb3bf82a9ccb87c811db28d127bef6d28697dd190dc1e875de3bfe69`;
R29 b7 dense teacher source SHA-256
`0f54780f42093cbbe863ffba5f5b0d6e542b867657d79ea822bed11128e42f92`.
The physical word alphabet and resource API remain those of the competition.
No coefficient fit, no acceptance, and no new official score are claimed.

## Dense shared physical banks

This is not a Walsh-island or sparse-support chart. Each of the 512 b5
word rows is decoded on the same full Givens tree. The global code chooses
nine dense shared programs inspired by pivoted teacher orbitals. A chart
row's bits are the XOR of a base and the activated programs, with the
nine-bit row label selecting the programs. A matched 512-row physical
control uses independent quantized teacher rows. Additional controls use
the first independent teacher anchors without mode guidance, or sixteen
independent teacher centers with five shared programs around them.
Center membership is real geometry, not a simulator shortcut.

Before paying for any coefficient fit, use the *actual decoded* rank-one
pair rows. Let Q be any orthonormal span containing them. Every possible
Gram is supported in Q and has rank at most RC=320. Thus the squared
necessary E2 is at least ||H||² minus the squared top-320 positive
eigenvalues of QᵀHQ. The weaker row-span-only bound is
||H||²−||QᵀHQ||², with square root. Full QR retains extra directions if
needed, so the certificate only relaxes each fixed chart. Both include
explicit small numerical slack. Without any physical-word restrictions,
the exact rank-320 PSD lower bound is **0.0117431 Ha**, too small to reject
the shape outright. The tried charts behave very differently:

| Bank with 512 decoded word rows | Median populated orbital labels | ≥32 labels | Necessary E2 floor (Ha) | Best ordinary exact static T/pass |
|---|---:|---:|---:|---:|
| Independent pivoted teacher rows | 54 | 420 | 2.408095 | 2,490 |
| First-anchor affine | 54 | 443 | 8.036829 | 1,374 |
| Mode-guided affine | 51 | 441 | 8.160199 | 1,376 |
| Sixteen teacher centers, five shared programs | 53 | 449 | 7.692339 | 1,380 |

All floors are for these exact sampled banks, not all possible dense
charts, all b5 geometry, or all affine programs. The shape-only
rank relaxation does not certify anything achievable. Even the best
fixed bank above is over 120× the 0.020 Ha E2 gate. No further fitting
is justified on these charts. The first-anchors variant outperformed the
original guide; heavy tails in the actual span matter more than summed
orbital coverage in the small spectral proxy.

## Exact decoder crossed the structural 30× resource budget

The ordinary lookup compiles the full literal angle table at once. The
new exact decoder splits the same literal table into a one-body prefix
lookup for the 76 fixed diagnostic words and an independently priced
affine bank. It computes the offset a−76 modulo 1024 without modifying
the selection register. Bit 9 is zero exactly on the 512 valid
two-body addresses; the lower bits activate the corresponding programs.
Compute/uncompute the borrowed bits, validity, and each controlled
program. With sixteen centers, a four-bit shared Boolean basis supplies
the exact high-address center lookup, independent of the actual center
word values. All output coupling is still XOR. Nothing in the runner or
its accuracy gate changes.

| Same words or bank | ANGLE T/pass | Peak ANGLE Q / scored Q | Cost at assumed λ=52 | Largest λ under 111.853M |
|---|---:|---:|---:|---:|
| Mode-guided, best ordinary wide search | 1,376 | 119 / 389 | 120.902756M | 48.10786 |
| Mode-guided, ordinary at same J9/L6/K0 as dedicated | 1,592 | 125 / 379 | 126.308572M | 46.04891 |
| Mode-guided, dedicated exact offset | **1,116** | 125 / 379 | **107.546556M** | **54.08237** |
| Sixteen centers, dedicated exact offset | **1,215** | 125 / 379 | **111.448740M** | **52.18877** |

Both dedicated circuits ran **73,728** separate real applications each,
covering every live/padded address, random dirty words, exact XOR,
clean workspace and phase, and undo. Exact resource API agrees with
both. The one-body table contributes 981 T/pass to either arrangement.
The fully dense 512-row bank adds only 135 T/pass for the simple
code (15 per batch), or 234 for sixteen shared-program centers
(26 per batch). This is a genuine resource-only feasibility result
for this family at **assumed** λ=52, not a verifier score or a measured
normalization. In particular the 7.692-Ha floor cannot be made
0.020 Ha just by lowering an ANGLE cost. One-body words were recomputed
from the actual target with diagnostic native W=0 for resource matching;
E1 was not qualified.

## Reproduce

Use the identical Submission 14 data and R29 dense teacher, official
verifier/Kickmix, and prior round modules `quantized_pursuit`,
`pair_geometry_price`, `compact_lookup_frontier`, `prefix_dfs`,
`rebase_lookup` and `check_words` on PYTHONPATH. One BLAS, OpenMP, and
Rayon thread. Each named output directory is initially absent.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
python test_affine_bank.py
python affine_dense_bank.py "$S14" "$TEACHER" primary --emit guided
python piecewise_affine_bank.py "$S14" "$TEACHER" piecewise
python affine_offset_oracle.py primary/guided-resource-skeleton.npz exact-global
python affine_offset_oracle.py piecewise/resource-skeleton.npz exact-piecewise --low 5
python compare_generic.py primary/guided-resource-skeleton.npz exact-global/receipt.json matched-wide.json
python lattice_tangent_bank.py "$S14" "$TEACHER" lattice
```

[Dense-bank spans and ordinary price](bank-span-and-resource.json) ·
[Piecewise span](piecewise-span-and-resource.json) ·
[Exact global-offset oracle](dedicated-global-exact.json) ·
[Exact piecewise-offset oracle](dedicated-piecewise-exact.json) ·
[Matched wide generic pricing](matched-wide-census.json) ·
[Low angle-bit direction control](lattice-tangent-span-and-price.json).
