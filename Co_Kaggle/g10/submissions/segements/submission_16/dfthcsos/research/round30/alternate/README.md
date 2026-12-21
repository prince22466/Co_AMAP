# Round 30: asymmetric precision at an exact resource price

Fixed original FeMoCo, unmodified verifier. This lane is separate from the
dense shared orbital bank. It changes where the tree is allowed to create
superpositions, or changes neighboring angular coordinates of groups, under
the actual compiled ANGLE price. Both E1 and E2 limits remain 0.020 Ha.
These are rejected chemistry experiments, **not competition scores**.
The 111.853 M ceiling is the arithmetic 30× threshold; calculations at
effective λ = 52 are counterfactual, not a measured physical normalization.

Input pins: Submission 14 `14d5cc25eb3bf82a9ccb87c811db28d127bef6d28697dd190dc1e875de3bfe69`,
Round 25 dense teacher `875a911c96df0e393e95bae8abe4a44d24d409ae6be8b8e4bbda3248781a3cfe`,
and Round 26 compact seed `d38bf9ed0a7c394d507301bcab1be57574b8da6895b356937a7b77dfc54c1d0c`.
Shape R20 × B31 × C15, declared five angular bits, J8 in every arm.
All copies preserve the 76 one-body angle words as lookup inputs.
The diagnostic offsets are unoptimized, so the resulting physical E1 is
not preserved; both chemistry and measured λ reject scoring.

## Whole-edge precision breadth trade

The dense teacher's original b6 angles are rounded on different dyadic
lattices per edge; words still use exactly five declared bits. The prior
cold allocator uses the occupied rotation norm, parent/child ray
displacement and weight magnitude as a cheap distortion proxy. The ratio
arm ranks permitted gains per increment of exact compiler price. The
gain-only control ignores the price in ranking but still requires the
same price cap. A single angular column can affect only its own J8 delta
batch and the following one. The implementation tests its incremental
circuit count against a full repricing.

The cold comparison reconstructs all coefficient blocks from zero with
the same matrix order and five complete exact rank-15 sweeps. It should
not be compared to the warm 1.47749 Ha R26 seed as though reoptimization
were matched. Groupwise Hungarian alignment maximizes mean squared ray
overlap before compact-seed transport (0.9698 in the receipt);
the same cold coefficient work is used for compact frozen and transport.

| Cold case | Exact E2 (Ha) | Relaxed QR floor (Ha) | ANGLE T/pass | λ=52 scenario |
|---|---:|---:|---:|---:|
| Uniform two-bit geometry, literal table | 2.575763 | 1.277136 | 1,485 | 112.730 M |
| Cold precision gain per charge | 3.417667 | 2.733134 | 1,461 | 111.799 M |
| Cold precision gain only | 11.191703 | 9.861081 | 1,458 | 111.682 M |
| Compact geometry, frozen | 2.257047 | 1.064105 | 1,459 | 111.721 M |
| Compact geometry, teacher transport | 2.290928 | 1.072605 | 1,461 | 111.799 M |
| Uniform five-bit dense teacher | 2.255824 | 0.833016 | 2,683 | 159.202 M |

The selected cold gain-per-charge schedule spends on 67 two-bit rotation
coordinates and only two genuinely mixing finer coordinates (remaining
six are one-bit). The gain-only schedule overconcentrates finer angles
along fifteen edges and leaves too much of the molecule unreachable.
Transport changed 10,398 cells but **lost** coverage and chemistry, not
just fit quality. Neither proxy decision should be promoted. The two
1,461-T arms were emitted and passed 81,920 independent dirty XOR and
undo checks each, including every explicit padding address and clean
scratch/no phase checks. Other counts in this table are exact-static.
Peak ANGLE Q120 and scored Q373 in these arms.

## Integer proof of missing molecular couplings

Every tree edge introduces a previously empty child. A one-bit angular
lattice only changes the sign of the currently occupied parent; at two
bits it can move that mass to the child but cannot split it. From three
bits onward both coordinates can be occupied. So the attainable joint
support of two orbital labels can be propagated exactly through the tree:
inherit the parent's reachable pairs when the child becomes reachable, and
allow `(parent, child)` together only at a splitting edge.

For **one fixed word table**, compute each row's support using exact
integer zeros of sine/cosine; no floating-point tolerance or QR rank
assumption is needed. A packed pair coordinate not supported in any row
cannot be restored by arbitrary coefficients. More strongly, a target
pair-product entry whose two packed coordinates never occur in a common
physical group is absent from the model. The Frobenius norm of those
missing entries is a lower bound before all PSD, coefficient rank and
other constraints. The separate QR bound is a stronger/different
relaxation on some arms; the two bounds are not added.

- Any uniform two-bit chart on this tree is axial. Its pure support floor
  is **1.929879 Ha**, independent of how any rows are chosen. The specific
  cold blocks have a grouped-support floor of **1.967155 Ha**.
- Under the selected 67-two-bit/two-finer schedule, even arbitrary choice
  of all allowed words cannot beat **2.749847 Ha**. The actual emitted
  chart represents 221/2926 pair coordinates and its observed
  grouped-support floor is **2.941313 Ha**.
- The compact transport's actual grouped-support floor increased from
  **0.348539** to **1.040365 Ha**; its matched geometry didn't preserve
  available pair couplings. These are scoped structural witnesses, not
  lower bounds on all price-compatible angle dictionaries.

## Direct residual-price cohort control

Start from the actual R26 coefficients rather than erase trained weights.
Use the analytic envelope derivative of the positive rank-15 group fit,
backpropagate through the real Givens chart, and offer lattice-step
corrections to multiple rows on a selected edge or two edges. The
CNOT output basis for each lookup batch is fixed at the start; each trial
is priced exactly in that basis, with the stock exact quotient fallback,
before an actual group-wise PSD trial refit. A finite difference test
confirms the derivative, and identical retained-geometry block visits
serve as the control.

All **480** in-budget, evaluated candidate group fits lost to the exact
unchanged same-visit fit. The R26 starting E2 is **1.477489253 Ha**; after
three matched sweeps the frozen arm and the treated arm both reach
**1.476590852 Ha**, same physical chart. Its relaxed union floor is
**1.064104969 Ha**. The frozen-basis emitter verifies **1,247 T/pass**,
Q120/Q373, 81,920 dirty checks; it is **103.497056 M** if λ=52, with
215 T/pass of modeled margin. The finite proposals did not exploit that
margin. This is not a proof against all local lattice moves or cheaper
coordinated charts. The certificate above shows that tuning coefficients
alone is also insufficient.

## Canonical axial basis and the coverage trap

Rounding every edge to two effective bits yields the same rays as the
canonical basis directions, up to irrelevant global vector signs.
Canonical encoding discards angles on inactive tree branches. The
2.575762951 Ha cold fit is unchanged (differences below 5e-14 Ha), while
the exact-static price falls **1,485→1,153 T/pass**. Full QR includes an
arbitrary null-space completion, so its relaxed floor can differ on
these duplicate axial features despite the physical equality. The
integer support floor above is invariant and the correct structural
comparison here.

Reinvest the canonical word budget in whole-edge splits. Use exact
integer group support to rank molecular pair energy, with diminishing
returns for presence in multiple groups. Compare with angular
distortion gain-per-price from the same starting words, shape, fit
schedule and exact lookup resource envelope. The optimizer stops if
there is no admissible improvement or after the 24-move limit.

| Canonical arm | Split moves | Packed coordinates | Missing grouped-support floor (Ha) | Exact decoded E2 (Ha) | ANGLE T/pass |
|---|---:|---:|---:|---:|---:|
| Unchanged axial chart | 0 | 76 | 1.967155 | 2.575763 | 1,153 |
| Group support first | 24 | 502 | 1.850988 | 2.629388 | 1,441 |
| Angular proxy first | 12 | 438 | 1.879747 | 2.636381 | 1,454 |

The support-first family was emitted with Q120/Q373, exact T×Q parity
with the official resource API, and all 81,920 dirty checks passed.
Its conditional λ=52 price is 111.022704 M. It beats the angle-proxy
arm but not the frozen axial chemistry. New available pair coordinates
replaced other useful directions rather than necessarily extending
the old span and reducing actual grouped error.

## Real exact cost gain without changing a molecular ray

In any fixed original tree chart, an angle whose parent is provably
unoccupied on that row is physically irrelevant; its child has not yet
been introduced and both inputs to the rotation are zero. Generate an
exact inactive mask using integer sine/cosine zeros. Preserve all live
words, plus the 76 one-body addresses. Try nearest, carry, zero, and
two-sided bit templates as **exact completions of the literal new ANGLE
table**, not changes to the molecular model. Every path is checked
against the actual decoded vectors, the true input address/padding
convention, and the same exact compiler family.

By filling an inactive slot from its nearest live batch on the *same*
J8 word lane, many adjacent `batch[k] XOR batch[k-1]` cells become zero.
This helps more than naive zeroing. The best exact-static uniform two-bit
price is **920 T/pass**, down from 1,485; the cold adaptive word table
goes **1,461→1,062** and the dense 5-bit one **2,683→2,564** (still an
over-budget family). Zero-only completion *increases* the price on the
compact seed and should not be used by default.

More importantly, on the **existing R27 compact winner** (pin
`82134e047f680190eeaa07b9a422ad27bc28846cbbe5d00048644a1e604624eb`),
same advanced basis optimization on both arms gives **1,405→1,379 T/pass**,
peak Q120 / scored Q373 and **exactly the same 1.4499258471714074 Ha** E2
with unchanged weights. The new family passed all **81,920** actual
dirty/padded XOR and undo checks. The independent official resource API
agrees. Its λ=52 scenario is **109.374044 M**, 26 more T/pass of
headroom than the old **110.382636 M**, still no 0.020 Ha E2 pass or
measured qualifying score. The emitted angle archive SHA-256 is
`0200ca0b51ed7dde7a8a1aadb914a1d15d8722ad7ad573ec90405ecc4f0829d0`.
This physical invariance is reusable at other precisions and batch sizes;
the magnitude of the saving is table dependent, not guaranteed.

## Preserve the old span before spending inactive-word savings

The failed sparse support arm above displaced some unique axial rays.
Keep one exact representative of every old axial direction in each
group, aggregate identical rays' channel weights onto that
representative, and only vary the previously redundant rows. This
preserves the full starting operator and expands rather than replaces
its geometric span. Price every real candidate after completing
inactive words from the nearest live batch; the physical word search
itself is still on the uncompleted chart, so newly activated branches
cannot accidentally inherit a dummy angle.

The frozen and expanded arms start at exactly the same E2
**2.575762951 Ha**; both use three matched warm sweeps. The 25-visit
expansion lowers decoded E2 from **2.245322962 to 2.234277064 Ha**
(**0.49%**) and lowers the missing grouped-support bound from
**1.967155357 to 1.793251602 Ha**. It represents 368 instead of 76 packed
pair coordinates. The emitted expanded chart costs **1,201 T/pass**
versus **912** in the unchanged completed axial chart, with peak
ANGLE Q120 / scored Q373 and **81,920** exact lookup checks passed.
This is **101.712624 M** in the λ=52 scenario, but the measured
diagnostic chemistry still falls far short of the gate. The small
gain shows why preserving old geometry is a better control than
maximizing coverage alone; it does not beat the 1.449926 Ha compact
anchor or represent a scored improvement.

## Reproduce

Use the identical `$S14`, `$DENSE` and `$COMPACT` inputs pinned above and
`$R27` for its exact merged compact chart. Follow prior round imports
(`quantized_pursuit`, Kickmix and the competition API, `compact_qrom`,
`compact_lookup_frontier`, `prefix_dfs`, `rebase_lookup`, `bounded_mixed`,
`iterated_basis`, and `check_words`). Set one BLAS/OpenMP/Rayon thread and
use fresh output directories.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
python test_asym_precision.py
python test_pair_support.py
python test_residual_precision.py
python test_unused_completion.py
python test_axial_reinvestment.py
python asym_precision.py "$S14" "$DENSE" "$COMPACT" numeric \
  --arms q2 adaptive gain compact transport q5
python pair_support.py "$S14" numeric support-receipt.json
python residual_precision.py "$S14" "$COMPACT" residual --sweeps 3 --passes 3 --evals 8
python canon_growth.py "$S14" "$DENSE" "$COMPACT" canonical --sweeps 5 --moves 24
python unused_completion.py "$S14" unused numeric/q2.npz numeric/q5.npz \
  numeric/adaptive.npz numeric/transport.npz residual/residual-price.npz \
  "$R27" --advanced merged
python axial_reinvestment.py "$S14" "$DENSE" canonical/base.npz reinvest --attempts 25
```

[Whole-edge allocation](allocation-receipt.json) ·
[Integer support proof receipt](support-receipt.json) ·
[Residual control](residual-receipt.json) ·
[Canonical growth search](canonical-growth.json) ·
[Completion static census](completion-static.json) · [Matched exact R27 completion](completion-merged-exact.json) ·
[Span-preserving reinvestment](axial-reinvestment.json).
