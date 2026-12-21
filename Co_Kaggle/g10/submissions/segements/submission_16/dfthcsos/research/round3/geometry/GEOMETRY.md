# FeMoCo: the legal tensor surface and the angle-word grid

This research used the original FeMoCo76o113e FCIDUMP, packaged fixed shifts and
S14 tree. It checked the **two-body reconstruction error E2 only**, in Ha. The
verifier's E2 gate is **0.020 Ha**. No arm here is a valid new submission or a
new score. The DFTHC representation is from [Low et al., §IV](https://arxiv.org/abs/2502.15882);
our packing, local ablation, and channel-birth checks are specific to this one
fixed competition instance.

## Why geometry helps

A unit orbital `u` maps to the rank-one projector `uuᵀ`, a quadratic Veronese
map from unit vectors with `u` and `−u` identified. Write `a(u)` for that
projector in isometric symmetric-pair coordinates (off-diagonals multiplied by
`sqrt(2)`). A group has `B` such atoms and `C` channels. The rows of
`X_g = W_gᵀ [a(u_gb)]_b` must all lie in that group's atom span. The two-body
target is the shifted molecular integral matrix `T`, and the reconstruction is
`G = XᵀX` with all channel rows stacked in `X`. A free rank-`R*C` PSD fit ignores
which rows share a dictionary and whether these dictionaries actually arise from
rank-one projectors. It can therefore pass a numerical error threshold that a
particular legal fit misses by orders of magnitude.

The word grid adds an arithmetic restriction: the S14 Givens chart uses angles
`2π k / 2^b`, not arbitrary points on the sphere. The corresponding exact sines
and cosines are algebraic values from roots of unity. We exploit the finite
integer representation in an encode/decode check, **not** by proving anything
with number-field arithmetic. Changing weights can preserve words, but it does
not guarantee unchanged LCU normalization or circuit score.

## Joint local fit versus controls

We moved unit orbitals in tangent directions `du ⟂ u`; the differential is
`da = svec(u duᵀ + du uᵀ)`. We also moved weights, preconditioned within each
resident atom span by SVD. The Gram differential is `dG = Xᵀ dX + dXᵀ X`.
Matrix-free damped Gauss–Newton avoids storing a dense Jacobian. Weight rotations
within a group preserve G (their skew-symmetric tangent is a kernel); the tests
verify this and damping stabilizes null directions. A line search accepts only
an improvement in exact continuous E2, then a separate round-trip through the
original integer-angle decoder measures E2 with the same weights. Rounding is
not versioned as a circuit or passed as verification.

| Shape (R/B/C) | Step controls | Continuous E2 after 3 steps | Best actual b8 words E2 |
|---|---|---:|---:|
| 16/20/20 | Same warm seed, no steps | 1.323416 | 1.351392 |
| 16/20/20 | Weight-only | 1.322501 | 1.350547 |
| 16/20/20 | Orbital-only | 1.297143 | 1.325365 |
| 16/20/20 | Joint | **1.277468** | **1.303947** |
| 27/15/12 | Same warm seed, no steps | 1.424157 | 1.447334 |
| 27/15/12 | Weight-only | 1.423386 | 1.446621 |
| 27/15/12 | Orbital-only | 1.396477 | 1.420388 |
| 27/15/12 | Joint | **1.381892** | **1.405866** |

Each step used at most 16 CG iterations. The comparison uses the same initial
shape, orbital dictionary and shift per arm, not a contest between all initializations.
At R16, even expanding to 16 joint steps and 24 CG iterations only reached
1.240588 Ha continuous and 1.268059 Ha at b8. Its last full proposed step would
have raised E2 from 1.242355 to 1.296865 Ha even though the tangent model
predicted 1.213757 Ha. Backtracking was necessary. Joint movement improves these
seeds, and changing atoms matters more than weights alone, but no such local
improvement is close to 20 mHa.

## Finite channel births: do the unused slots help?

A dormant channel is exactly zero in these files. Its first-order contribution
`d(x xᵀ)` is zero at `x=0`. A finite move `x = sqrt(λ) q` adds `λ q qᵀ` for a unit
`q` in the same group's existing atom span. For each group with a dormant slot,
choose `q` as the top eigenvector of `T−G` compressed to that span, then take the
best positive `λ = qᵀ(T−G)q`. The squared E2 decreases exactly by `λ²`, checked
against full packed Gram reconstruction. This is a finite sum-of-squares move,
not approximation by a first-order step. It keeps all stored orbital words and
R/B/C unchanged and changes only previously zero coefficients.

| Joint seed | Births / dormant slots | E2 before (Ha) | E2 after (Ha) |
|---|---:|---:|---:|
| R16 after 3 steps | 82 / 82 | 1.303947 | 1.301365 |
| R16 after 16 steps | 81 / 82 | 1.268059 | 1.265919 |
| R27 after 3 steps | 53 / 53 | 1.405866 | 1.404520 |

Filling the dormant slots improves E2 by at most 0.20% immediately on these
seeds. In a matched seven-step joint refit starting from the extended R16 b8
words, the birth arm ended at 1.233971 Ha after rounding versus 1.234642 Ha
for the no-birth control (0.054% lower). The larger gap is in finding better
orbital directions and grouping rather than filling reserved channel count. This is evidence against
these **particular** resident dictionaries, not an impossibility result for any
shape. A useful next test would change a group/dictionary (e.g. split or relocate
an atom in a direction picked using the off-span residual), compare it against
a matched refit, then repeat the exact-word and full-verifier gates before
promoting. Neither a continuous fit nor an analytic matrix bound is a score.

## Reproduction

Use the pinned scorer from repo commit `ba3eb4a14e0df3d164ae21316f5e8a9113a75551`,
hydrated official FCIDUMP sha256 `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd`,
NumPy/SciPy and the fit lane's `continuous-r16.npz` and `continuous-r27.npz`.
`TREE` is the fit lane's `fit-r16-b20-c20-b8/diagnostic_seed.npz`, from which only
`tree_edges` is used. Retain the output JSONs and their input hashes, not the
large rejected candidate archives, if incorporating this record into the PR.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$NUMERICAL_DEPS:$PINNED_SCORER_DIR"
python fe_veronese_gn.py --selftest
python fe_veronese_gn.py --seed-npz "$FIT/continuous-r16.npz" --tree-npz "$TREE" --out gn-r16 --bits 8 --steps 3 --cg-steps 16 --modes joint weights orbitals
python fe_veronese_gn.py --seed-npz "$FIT/continuous-r27.npz" --tree-npz "$TREE" --out gn-r27 --bits 8 --steps 3 --cg-steps 16 --modes joint weights orbitals
python fe_veronese_gn.py --seed-npz "$FIT/continuous-r16.npz" --tree-npz "$TREE" --out gn-r16-extended --bits 8 --steps 16 --cg-steps 24 --modes joint
python fe_secant_birth.py --archive gn-r16/diagnostic-joint.npz gn-r16-extended/diagnostic-joint.npz gn-r27/diagnostic-joint.npz --out birth
python fe_veronese_gn.py --seed-npz birth/gn-r16-extended.npz --tree-npz "$TREE" --out gn-r16-birth-after --bits 8 --steps 7 --cg-steps 16 --modes joint
python fe_veronese_gn.py --seed-npz gn-r16-extended/diagnostic-joint.npz --tree-npz "$TREE" --out gn-r16-control-after --bits 8 --steps 7 --cg-steps 16 --modes joint
python check_packed_e2.py gn-r16/diagnostic-joint.npz
```

Synthetic JVP finite differences, adjoint identity, exact linear-loss formula,
and skew gauge-null tests passed. On R16's 3-step b8 joint output, packed E2
and the official angle-word E2 kernel agreed within `3.56e−15 Ha`. The parity
probe fills unrelated one-body inputs with dummy values, so it is strictly an
E2 check and not a full verification run.
