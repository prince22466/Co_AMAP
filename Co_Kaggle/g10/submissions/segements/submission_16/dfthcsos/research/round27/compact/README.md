# Round 27: pricing additional pair directions near the hypothetical 30× resource budget

**Fixed original FeMoCo instance only. These are not accepted submissions or speedup claims.**
The default 20 mHa two-body accuracy gate is unchanged and none of these candidates passes
it. ANGLE circuit exactness and chemistry correctness are separate receipts. The λ=52
budget is only a counterfactual resource test. The seed is Round 26's enriched b5 exchange
(20 groups × 31 orbitals × 15 channels, SHA-256
`d38bf9ed0a7c394d507301bcab1be57574b8da6895b356937a7b77dfc54c1d0c`).
All arms preserve the 76 one-body and 620 two-body seed words at their original addresses.
The target pin is Submission 14 SHA-256
`14d5cc25eb3bf82a9ccb87c811db28d127bef6d28697dd190dc1e875de3bfe69`.

| Arm | Exact word E2 (Ha) | ANGLE T/pass | Peak ANGLE Q / scored Q |
|---|---:|---:|---:|
| R26 seed | 1.4774892534 | 1,246 | 120 / 373 |
| Equal-sweep R20 fixed words or R21/R22 zero-geometry control | 1.4764795834 | 1,246 | 120 / 373 |
| R21: five priced residual rays | 1.4580750179 | 1,329 (emitted) | 120 / 373 |
| R22: four priced residual rays, second group empty | 1.4645479870 | 1,420 (census only) | 120 / 373 |
| R21: 16-word affine address tile | 1.4690070164 | 1,320 (emitted) | 120 / 373 |
| R21: 7-orbital full symmetric clique (28 rows) | 1.4595111486 | 1,278 (emitted) | 120 / 373 |
| R21: disjoint five-ray + 16-word affine tile | **1.4499258472** | 1,405 (emitted) | 120 / 373 |

All four emitted families passed 10 × 4,096 × 2 = 81,920 applications of the exhaustive
exact lookup check: random dirty word registers (seed 52144), every valid and padded
address, XOR, unchanged address, clean scratch, no phase defect, and undo. On R21,
reoptimizing only the exact CNOT output basis for the selected words reduced the
greedy arm from its conservative 1,441 T in-loop estimate to 1,329 T. The affine
block had lower T and lower relaxed global projection floor but worse E2, despite
offering sixteen distinct rows. The disjoint union improves E2 by 1.80% over the
matched refit and costs 1,405 T after recomputing the output basis (1,504 T
before candidate repricing), which leaves 37 T of margin at λ=52. The seven-orbital
clique is 51 T cheaper than the five dense rays for nearly the same E2. None pass
the 0.020 Ha E2 gate.

## Methods and decisions

- **Residual rays:** diagonalize the remaining packed-pair target; project candidate
  representable rank-one orbital features off the new group's current span. Rank by
  mixed strength and self strength, then fit exact positive-semidefinite block
  coefficients for the shortlist. At each accepted move, exact static compiler
  price at J=8 rejects any row placement above the R-shaped λ=52 resource envelope.
  Fresh output basis compilation is applied after selection. Old-group coefficients
  are fixed during proposals and all reported arms get the same four final refit
  sweeps. The equal-capacity control allows an extra group with only the old e0
  direction (identical E2 to the fixed-word extra-work control).
- **Affine tile:** four independent address-bit generators yield sixteen distinct
  legal words on one aligned 16-row block (affine over the word bits, not over
  orbital angles). Candidate generators come from actual quantized residual rays;
  selection still uses exact decoded geometry. The strongest affordable of the
  priced proposals was sparse, centered on a residual ray, at addresses 704–719.
- **Orbital clique:** use the canonical orbital axes and a single normalized
  polarization of each pair. The resulting k(k+1)/2 diagonal/pair feature
  rows exactly span the symmetric square on k orbitals, with no dense chart.
  Beam-search candidate orbital sets against the packed residual; the 5/6/7-orbital
  controls improve progressively (1.4641154955 / 1.4619504307 / 1.4595111486 Ha)
  as 15/21/28 word rows become available. Circuit price stays low because these
  rows use very few nonzero angle words. The emitted 7-orbital clique uses
  only 32 additional T/pass over the R26 prefix. Linear extrapolation of the
  measured marginal costs is not on budget, but a new layout could change those
  costs; this is not a resource impossibility proof.
- **Append-only quota:** let S be the retained packed-pair row span. With m added
  directions, the Gram matrix projected outside S has rank at most m on that
  side. Eckart–Young on the one-sided projection yields a necessary E2 floor;
  also bound the outside PSD block and the two transposed cross blocks separately.
  The rank-256 SVD model rejects m=31 (floor 0.323010 Ha), 62 (0.171416 Ha), and
  124 (0.063196 Ha); 240 is still 0.020116 Ha. This is a numerical necessary
  count, not a guarantee of success at 241 directions. It is conditional on
  preserving the seed span, and ignores grouping and physical rank-one
  restrictions on the additions. The adjacent quota analysis provides the stronger
  robustness check for this takeaway: deliberately keeping all 620 QR columns
  as a seed-span relaxation still requires **at least 229 new independent pair
  directions**. With 31, 62 and 93 new directions, E2 cannot be lower than
  0.313185, 0.161216 and 0.093844 Ha respectively. Even 228 directions leave at
  least 0.020108 Ha; the 229 result is a necessary lower bound, not a witness.
  Thus none of one-, two-, or three-group appends of 31 rows can pass from this
  seed, however those rows are optimized. A more productive compact search needs
  to rebuild the global dictionary, rather than adding a handful of rows around
  this prefix.

## Reproduction

Use the identical Submission 14 input and exact Round 26 seed, plus the competition
verifier / Kickmix, and prior round modules `quantized_pursuit`, `teacher_union`,
`compact_lookup_frontier`, `prefix_dfs`, `rebase_lookup`, `iterated_basis`,
`bounded_mixed` and their dependencies on PYTHONPATH. One BLAS, OpenMP, and Rayon
thread was used. The output directories must not yet exist.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
python residual_append.py "$S14" "$B5" growth --groups 1 2 --active 12
python emit_residual_append.py "$B5" growth/R21.npz growth/emitR21 --refine
python affine_tiles.py "$S14" "$B5" tile21 --groups 1
python emit_residual_append.py "$B5" tile21/tiles.npz tile21/emit --refine
python orbital_clique.py "$S14" "$B5" clique21
python emit_residual_append.py "$B5" clique21/clique7.npz clique21/emit7 --refine
python combine_expansions.py "$S14" "$B5" merged21 growth/R21.npz tile21/tiles.npz
python emit_residual_append.py "$B5" merged21/merged.npz merged21/emit --refine
python frozen_rank_bound.py "$S14" "$B5" svd-frozen-rank-bound.json
python ../quota/extension_quota.py "$S14" fullQR-frozen-rank-bound.json "$B5"
python test_expansion_geometry.py
```

All files here are text reports, reproducible code, or text receipts. The candidate
archives and compiled circuits were local outputs, not checked in.
