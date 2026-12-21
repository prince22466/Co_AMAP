# R25 geometry: quantization-aware retraction checks

Scope: unchanged FeMoCo molecular chemistry only. The first rung
remains 4.851791× (cost at most 691,620,776.85). The R24 starting
chart is R33/B59/C28 at b7, SHA
`2818e9d594265cc896253beb915e19b6785c1fbbc11e756ef4f8b2ebfef10b0d`;
its exact E2 is 0.3465029996710752 Ha. No experiments here change
the organizer FCIDUMP, shifts, scoring, or other segments. Metric
counts are separate from a complete verifier replay.

## Same-seed controls

Four profiles share identical starting circuit words, decoded rays,
coefficient seed, visited groups, and 3 final PSD refits. Frozen has
no geometry update. For the other arms, first project each group
onto its current optimal rank-C coefficient subspace and then optimize
on the unit spheres. Coupled pairs use cosine-weighted fitted-channel
and signed physical residual cross terms to match neighboring groups.
No communication between unrelated geometry slots or external assets
enters the fit.

| Strategy | exact E2 (Ha) | fixed union-span lower bound (Ha) | forward T (static J5/Q120) |
|---|---:|---:|---:|
| Frozen words | 0.343193918 | 0.140536780 | 8,857 |
| Single-group manifold update | 0.279490080 | 0.099509714 | 8,860 |
| Pairwise coupled manifold update | 0.286071661 | 0.102353933 | 8,856 |
| Pairwise + multi-amplitude + curvature-guarded integer repair | 0.273746479 | 0.098490437 | 8,855 |

Pairing alone did not beat independent single-group retraction. The
curvature step considers real integer moves using an exact one-physical-row
quartic when ranking, then evaluates combinations against the true
squared molecular loss. The augmented pairwise arm makes more exact
candidate checks; it is not interpreted as a speed advantage or gain
at strictly matched evaluation count. Its affordable static bill
concerns prior one-body words and excludes actual effective normalization.

## Spectral variable projection directly in angle coordinates

For each group, derive its active packed-ray span by an SVD of the current
decoded physical features, clip the block's eigenvalues to the positive
rank-C spectral part, and differentiate with respect to the Givens chart
using the envelope derivative. This never entrusts the coefficient fit
to L-BFGS. The optional regularizer has a periodic minimum at each legal
b7 word and is scaled by a positive local molecular curvature proxy.
It influences continuous proposals only; acceptance always evaluates
the unmodified objective on integer rotations. Regularization and
unpenalized controls use same per-group L-BFGS limits, proposal scalar
set and post-fit count.

| Fixed run | exact E2 (Ha) | fixed union-span lower bound (Ha) | forward T (static J5/Q120) |
|---|---:|---:|---:|
| Unpenalized variable projection | 0.284908910 | 0.108591233 | 8,965 |
| Periodic penalty strength 0.30 | 0.272287417 | 0.102631808 | 8,938 |

The matched chemistry gain is 4.43%; it is not a new verification
milestone. More orbital changes are necessary; exact coefficient
reweighting of a fixed chart cannot reach 0.020 Ha from these spans.

## Reproduce

Use the official S14 archive, same dependencies and pinned R24 inputs.
Add Round 24 wide, controls and multigroup helpers, Round 21 decoded-support
helper and Round 18 low-rank helper directories to the ordinary
FeMoCo import path. Pin OpenBLAS/OMP/Rayon to one thread. Use new output
paths for each invocation.

```sh
python test_coupled_retract.py
python test_profiled_angles.py
python coupled_retract.py "$S14" "$R24_ARCHIVE" "$OUT/coupled" --steps 22 --arms frozen single paired lattice
python profiled_angles.py "$S14" "$R24_ARCHIVE" "$OUT/profiled" --steps 22
python profiled_angles.py "$S14" "$OUT/profiled/vp-0.3.npz" "$OUT/profiled2" --steps 35 --penalties .30
python deferred_quant.py "$S14" "$R24_ARCHIVE" "$OUT/delayed" --steps 22
python quant_tree.py "$S14" "$OUT/coupled/single.npz" "$OUT/tree" --steps 22
bash check_geometry.sh "$OUT/coupled/single.npz" "$OUT/coupled/receipt.json" single "$OUT/audit-single" "$R24_WIDE_SCRIPTS"
OFFSET_STEPS=0 bash check_geometry.sh "$OUT/profiled/vp-0.3.npz" "$OUT/profiled/receipt.json" vp-0.3 "$OUT/audit-profiled" "$R24_WIDE_SCRIPTS"
```

The check uses unchanged R24 physical offset fitting and exact simultaneous
coefficient/offset rotation, recompiles all actual 76 one-body words, and
verifies the entire dirty/padding/XOR/undo family. The subsequent score
audit uses unchanged geometry and resource accounting. A pre-rejection
product is only a counterfactual cost; it is never a fully verified
speedup unless chemistry also passes.

## Continuations and measured resource audits

A second profiled around-grid pass starts from the first penalty variant.
With 35 local iterations and 3 matched PSD refit sweeps, exact word E2
falls from **0.272287417 to 0.238668829 Ha** (12.35% below its seed, 31.12%
below the round start). The fixed global span floor is **0.090431 Ha**.
The static exact lookup compiler census uses 9,025 forward T before
replacing the one-body words. Matching the move count of the frozen
coefficient control is qualitative because it does not do angle proposals.

Separate longer continuous retraction dropped continuous E2 to
0.209725 Ha, but the delayed projection and curvature-stabilized refits
returned only **0.270592 Ha** on b7 words (8,860 static T/pass,
0.114295 Ha fixed-span floor). This is a finite precision gap, not a
continuous-chemistry solved case. Normalize before comparing any cost.

| Audited geometry (before bespoke E1 integration) | Word E1 (Ha) | Word E2 (Ha) | λeff after rotating physical coefficients | Exact lookup T/pass | Conditional whole cost |
|---|---:|---:|---:|---:|---:|
| Single-group | 0.076652 | 0.279490 | 65.169614 | 8,863 | 629.516M |
| First profiled periodic | 0.099249 | 0.272287 | 55.958510 | 8,942 | 543.997M |

Both emitted tables above passed 245,760 dirty/padding/XOR/undo checks;
peak ANGLE width 120 and scored Q391. The paired channel/offset
transformation did not alter either molecular error. Both chemistry
errors still miss 0.020 Ha in these geometry artifacts. E1 joint
integrations are independent follow-up work.

The second profiled pass compared with **0.271453190 Ha** after an
otherwise matched frozen chart coefficient pass and 3 final refits,
not just its 0.272287 seed. End-to-end accepted integer E2 fell by
12.08% versus the frozen-word comparator. No coefficient-only claim
follows from the stronger exact fit.

Adaptive angle-tree controls did worse than the original common tree
on identical continuous candidate rows from a later isolated retraction.
Original E2 0.273177 Ha; least-bad learned 0.292481 (weighted),
0.297312 (mass-normalized), 0.315031 (shallower), and 0.323110
(randomly permuted valid tree). The learned weighted topology does
cut the exact compiler's static angle bill 8,857 to 8,824 T/pass,
but that does not make up the chemistry regression. All candidates
use valid rooted chart order, and the synthetic test checks official
word decode against the independent encoder. This separate small
greedy angle-grid screen supplements other R25 topology checks.

A residual-driven finite-ray exchange builds 180 physical rank-one
candidate directions from eigenmatrices of the true packed residual.
For every group, test up to two replacements in 5 low-rank-marginal
slots, with either exactly 18 guided or 18 seeded random proposals.
The exact molecular block checks operate in a QR-compressed joint span,
without first estimating a coefficient score. This reached 0.268282 Ha
guided vs 0.270168 matched random at the 0.272287 Ha first-profile seed,
with equal static lookup T/pass 8,938. Helpful but far smaller than
the profiled manifold continuation.

```sh
python test_quant_tree.py
python test_exchange.py
python coupled_retract.py "$S14" "$OUT/profiled/vp-0.3.npz" "$OUT/profiled2-control" --steps 35 --arms frozen
python orbital_exchange.py "$S14" "$OUT/profiled/vp-0.3.npz" "$OUT/exchange" --swaps 2
OFFSET_STEPS=0 bash check_geometry.sh "$OUT/profiled2/vp-0.3.npz" "$OUT/profiled2/receipt.json" vp-0.3 "$OUT/audit-profiled2" "$R24_WIDE_SCRIPTS"
```

The second profiled chart compiled and passed all **245,760** isolated
lookup checks at **9,029 T/pass**, scored Q391, peak ANGLE Q120,
including the actual newly fitted one-body words. Exact physical
channel reorientation measured `lambda_eff=54.074956369`, gap
4.374842706 Ha, E1 0.099942481 Ha and E2 0.238668829 Ha.
The independently calculated product **529,365,000.90** is therefore
**6.3389× before chemistry rejection**. It leaves 23.46% budget margin
for subsequent one-body integration, but neither E1 nor E2 passes
this isolated geometry artifact. See `profiled2-analytic.json`
and `profiled2-lookup.json`.

A separate short recombination test considered older delayed, paired
and single-group charts for every current group. Two same-matched
sweeps and three PSD refits admitted **zero geometry transfers across
all 33 groups**. Result 0.237981 Ha versus 0.237934 Ha frozen is just
a weight-refit scheduling control, not a geometry gain. This is a
bounded negative on the tested donor library; it does not rule out
new jointly trained geometry.

```sh
python recombine_geometry.py "$S14" "$OUT/recombine" "$OUT/profiled2/vp-0.3.npz" \
    "$OUT/delayed/delayed.npz" "$OUT/coupled/lattice.npz" "$OUT/coupled/single.npz"
```
