# Round 20: shared dense FeMoCo charts and cost-invariant exact b6 windows

## 1. Dense shared-chart stress test

For the fixed R19 hybrid continuation (20 groups × 31 orbitals × 15 channels), let the left skew generator K rotate every orbital in a set of groups by a common Q=exp(K). The resulting packed pair features, and thus the represented two-body Gram, change simultaneously across those groups. Starting from the archived weights, the code differentiates the squared residual through the packed features. Observed finite difference and analytic derivative agree. Compare one global chart or four independent, contiguous five-group charts, versus same-norm seeded random skew generators. At each geometry, run the same three cyclic coefficient-fit sweeps from zero so the figures below are **matched cold restarts**, not an improvement over the 2.08549 Ha warm checkpoint.

| Chart | Maximum generator operator norm | Changed six-bit words | Exact-word E2 | J8 lookup T/pass |
|---|---:|---:|---:|---:|
| Frozen | 0 | 0 | 2.847978 Ha | 1,088 |
| Learned global | .075 rad | 36 | 2.848213 Ha | 1,114 |
| Learned global | .180 rad | 5,419 | 2.879778 Ha | 3,003 |
| Random global | .180 rad | 29,986 | 3.792681 Ha | 3,059 |
| Learned four-chart | .075 rad | 100 | 2.848001 Ha | 1,178 |
| Learned four-chart | .180 rad | 9,759 | **2.837444 Ha** | **3,055** |
| Random four-chart | .180 rad | 27,713 | 3.485960 Ha | 3,063 |

Four learned charts beat the matched random control and the fixed cold-start fit by only 0.37%. The continuous four-chart fit reached 2.687127 Ha after the same 3 sweeps; quantization is not the whole gap. The learned .180 rad chart projects to 183.301M at hypothetical lambda_eff=52, outside even the floor-derived resource envelope. The .075 rad changes add cost without improving this matched fit. Smaller or random rotations are not a useful main line on this archive. Group-aware witnesses reject all tested fixed geometries at the 0.020 Ha E2 gate. See the [full screen](dense-screen.json).

## 2. Exact lookup-cost invariant perturbations

An aligned 64-row window is a single value of the high address bits for the existing quotient DFS with six low-address variables. XOR any fixed six-bit angle-offset mask on the entire window. The change to the bit table depends **only on high address**; applying adjacent ANGLE batch XORs keeps it pure-high. It has no monomials involving both high and low variables, so it leaves the mixed signatures and their quotient DFS Toffoli count unchanged. Output linear gates can differ. This assertion is limited to the used six-low-bit layout. In the 696-row archive, complete windows 2 to 9 are eligible: windows with any pinned one-body row or padded address are excluded. Both the word and J7/J8 deltas are checked, and exact emitted J8 circuits are checked independently for XOR, dirty words, padding, workspace and undo.

The finite gradient experiment ranks one-column, one-window rotations using the decoded orbital gradient (including sine and cosine path effects); it then checks against a matched rank-15 PSD local fit, not the surrogate. The unrestricted run tried 7 physically changing offers; the offset-1–3 run tried 12. None won against the matched fixed-word update. Fixed-word run progress to 2.084678 Ha on the second control is not an orbital improvement. In particular a surrogate decrease can hide a large real regression because the same offset moves strong rows that have no beneficial residual direction.

[Independent emitted probe](window-proof.json): physical window 8, zero-based angle 21, offset 3 changes 8 decoded orbital projectors across groups 14–16 while retaining exactly **1,088 T/pass at Q128** for J8 (1,339 T/pass at Q122 in the J7 count). All **81,920** dirty/padded XOR and undo applications passed. This particular edit makes matched E2 worse: 2.085487 to 2.099085 Ha.

A third run penalized large tilts of high-weight rows and removed completely dormant columns from the rankings so they could not win the shortlist by scoring zero. Six of eight proposals passed the matched exact local fit, changing 192 angle words at unchanged ANF mixed signatures. The final matched E2 delta was **2.085472866 to 2.085443274 Ha**, a 0.0296 mHa improvement. This is a tiny useful check, not a geometry breakthrough. The matched result and full accounting are in the [live-support screen](window-live-screen.json).

Pure-high edits provide a real, exact compiler degree of freedom, not a simulator shortcut. Gains in the one-column form were too small to continue as the main lane. Use these as a cost-neutral basis when proposing target-weighted coordinated masks, or couple to a small measured mixed-rank allowance that can distinguish poorly fit directions from high-impact incumbent rows. Do not spend further attempts ranking only a first-order residual surrogate.

## Reproduction

Use the original hydrated FeMoCo FCIDUMP, fixed S14 file, standard six-bit quantized_pursuit, compact_integer, unlock_sixth, and exact quotient compiler imports. Add the R12 frontier (dead_branch_completion), R18 lowrank (spectral_frames) and R19 witness directories. The MIX input is the R19 five-sweep hybrid continuation diagnostic.npz (SHA-256 d7eefa780aabb71d34d5e3785a9dbac83a28d90e234c6c5d8cbd8c406e637947); generate it from the R19 recipe. Inputs and output hashes are recorded in the JSON receipts.

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
    python atlas_retraction.py "$S14" "$MIX" "$OUT/dense"
    python window_atlas.py "$S14" "$MIX" "$OUT/window" --attempts 8 --sweeps 1 --check
    python window_atlas.py "$S14" "$MIX" "$OUT/window-small" --attempts 12 --sweeps 1 --max-offset 3 --check
    python window_atlas.py "$S14" "$MIX" "$OUT/window-live" --attempts 8 --sweeps 1 --max-offset 3 --curvature 6 --filter-dormant --check
    python verify_window_probe.py "$S14" "$MIX" "$OUT/probe" --check

These are fixed shifted two-body E2 diagnostics and exact/static ANGLE prices. No E1, complete official verifier pass, candidate promotion, or 30× result is claimed.
