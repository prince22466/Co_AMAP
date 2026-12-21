# Round 26: legal FeMoCo expansion past 2,048 addresses

## Expand existing adapted groups without removing their rays

Starting from the joint R25 chemistry diagnostic R33/B59/C28 b7,
keep every two-body word and physical row, append groups designed
from leading *positive* residual eigendirections, and solve the
same rank-c groupwise coefficient refits. All results below use the
unchanged molecular two-body word evaluator on the decoded chart.

| Shape | Live addresses | Exact word E2 | Fixed union floor | Emitted forward lookup T |
|---|---:|---:|---:|---:|
| R33/B59/C28, matched fixed geometry | 2,023 | 0.238110864 Ha | 0.090431012 Ha | Round 25 baseline 9,038 |
| R34/B59/C28 | 2,082 | 0.230936778 Ha | 0.082411382 Ha | **9,397** |
| R35/B59/C28 | 2,141 | **0.227004776 Ha** | **0.077520321 Ha** | **9,890** |

R34 and R35 each pass 491,520 XOR, dirty-register, padding and undo
applications, peak ANGLE Q122, scored Q393. These are isolated exact
lookups plus real molecular E2 diagnostics, not acceptance. None of the
listed word E2 values is inside 0.020 Ha.

## Why the address cliff was avoidable

In a global algebraic-normal-form layout, selecting a high address
sheet with a global difference function introduces the dense lower sheet
into the high difference. The new emitter treats the top selection
bit as a disjoint sheet selector. It computes the already-dense lower
2,048-address sheet through conditional cached mixed terms, directly
emits the upper sheet page-by-page, and omits pages known to be all
zero (including actual padding). Between the two sheets it uncomputes
workspace and restores the address bit. Output basis transforms are
local, paired, and exact on arbitrary incoming registers; XORs in
unused periods remain identity.

On the same **real R34** table, the best stock global quotient
layout screens at 17,324 T/pass, peak122, total T41,768 / scored Q393,
while the checked split emitter uses **9,397** T/pass, total T25,914 /
scored Q393. This lowers forward lookup T by **45.76%** and allows
effective normalization **≤67.91114** under 691.621M, compared with
**≤42.13391** for that tested old layout. The resource headroom was
not obtained by altering the word evaluator, shortening any tree
or ignoring illegal/unused inputs. Synthetic tables also pass
exact dirty/padding replay for live lengths 2,077 and 2,140 and
11-bit length 1,137.

## Separate alternative: moving to R32/B61 under the 11-bit cliff

Dissolve the lowest packed-Gram-energy group and distribute its
candidate rays and residual-predicted rays into the two spare slots
of each retained group. All existing 59 rays in each receiving
group are retained (unlike R25's destructive group split).
Orthogonalize each candidate against the recipient span and select
by exact rank-c marginal benefit on the local true residual.
With six matched fits, mixed residual-guided donation reached
**0.236702451 Ha** versus **0.238067100 Ha** for frozen R33.
Donor-only and random controls are identical at 0.242475654 Ha
because no extra random ray survives. This is a small local gain,
not evidence that the R32 shape is near the gate; focus on the
more powerful address-cliff escape first. [Donation readouts](donation-receipt.json).

## Replay

Set S14 to the pinned baseline, R25 to the normalized Round 25 joint
champion (SHA in the receipts), and add the Round 24 wide, low-rank and
multigroup helper directories, Round 21 support audit, and this folder
to the established research module path. Use one numerical BLAS/Rayon
thread and the official hydrated FeMoCo FCIDUMP. Watch each exact
archive SHA after regeneration.

```sh
python test_disjoint_pages.py
python test_donation.py
python donor_reallocation.py "$S14" "$R25" "$OUT/donor" --modes mixed donor random --extra-control
python add_group.py "$S14" "$R25" "$OUT/add" --extra 2
python disjoint_pages.py "$OUT/add/R34.npz" "$OUT/lookup34"
python disjoint_pages.py "$OUT/add/R35.npz" "$OUT/lookup35"
```

[Matched expansion](expansion-receipt.json) · [Real R34 same-table
stock comparison](r34-price-comparison.json) · [R34 exact lookup](r34-lookup.json)
· [R35 exact lookup](r35-lookup.json).

## Measured physical normalization and higher expansion

The b7 physical shift fit and exact paired LCU-column orientation
rotation are distinct from changing the two-body approximation. Refit
the actual 76 one-body word rows and native shifts. Then measure and
recompile, rather than holding the placeholder one-body price.

| shape | E1 | E2 | exact T/pass | measured effective λ | pre-rejection product |
|---|---:|---:|---:|---:|---:|
| R34 | 0.073072 | 0.230937 | 9,390 | 61.600525 | 627.013M |
| R35 | 0.083333 | 0.227005 | 9,883 | 55.898372 | 593.313M |

Both real normalized circuits pass 491,520 dirty, pad, XOR and undo
applications and the unchanged static resource API. Both still fail both
chemistry errors at this stage. The measured R35 result is below the
first-rung cost cap before applying additional E1 polishing; do not
call the cost result a verified score.

From the fitted R35 checkpoint, three more residual groups at the
same width reduce matched E2 from **0.225798723 to 0.219257977 Ha**.
The R38 fixed-span floor is 0.064598884 Ha. Its separate actual
12-bit lookup passes 491,520 checks at **11,367 T/pass / peak Q122**,
scored Q394, total T30,347, requiring effective λ≤57.843697. This
is a conditional resource envelope, not a measured R38 normalization.

```sh
bash normalize.sh "$OUT/add/R34.npz" "$OUT/lookup34/receipt.json" "$OUT/normalized34" \
    "$SHIFT_SOLVER" "$LCU_SOLVER" "$PAGE_SOLVER" 3
bash normalize.sh "$OUT/add/R35.npz" "$OUT/lookup35/receipt.json" "$OUT/normalized35" \
    "$SHIFT_SOLVER" "$LCU_SOLVER" "$PAGE_SOLVER" 2
python add_group.py "$S14" "$OUT/add/R35.npz" "$OUT/larger" --extra 3 --only-final --seed-sha "$R35_SHA"
python disjoint_pages.py "$OUT/larger/R38.npz" "$OUT/lookup38"
```

[Measured R34](r34-physical-lookup.json) · [Measured R35](r35-physical-lookup.json) ·
[R38 fit](r38-fit.json) · [R38 lookup](r38-lookup.json).

## Apply the architecture to an independent R26 geometry

Repeating the exact same group-extension rule on the outside lane's
0.2042490418 Ha metric-wave archive, rather than the older R25 point,
gives **0.195907410 Ha**, vs **0.203903043 Ha** with no expansion after
three identical global coefficient sweeps. The new shape is once
again R35/B59/C28 b7, fixed-span floor 0.065242763 Ha versus
0.075443994 Ha for the frozen alternative. This is a genuine shape
and lookup result, not a stronger E2 claim than every independent
R26 lane. The original source SHA and exact word metrics are in the
fit receipt.

```sh
python add_group.py "$S14" "$WAVE" "$OUT/wave" --extra 2 --only-final --steps 3 --seed-sha "$WAVE_SHA"
python disjoint_pages.py "$OUT/wave/R35.npz" "$OUT/wave-lookup"
```

[Metric-wave shape transfer](wave-fit.json) ·
[Exact transferred table lookup](wave-lookup.json).

## First checked joint E1+cost result beyond 2,048 addresses

Run the generic exact one-body word/native-offset solver on the
normalized old-seed R35 physical archive. Same E2 to machine
precision (0.227004776 Ha), **E1 0.017137641 Ha passes 0.020** at
step 7. Measured physical normalization is **62.059690319**.
The independently recompiled **12-bit** lookup passes **491,520**
applications at **9,891 T/pass**, scored Q393 and peak ANGLE Q122.
Total T27,024 and measured pre-rejection product **659,100,720.97**
are within the cap, and imply **5.09118× only before chemistry
rejection**. This demonstrates that the widened address shape and
different emitter survive a real E1 solve and cost measurement.
It is still not an official pass because E2 is outside tolerance.

```sh
python polish_e1.py "$NORMALIZED_R35" "$OUT/polished" --arms alternating \
    --iterations 32 --rounds 16 --max-cost-product 10700000 --stop-at-E1 .0177
python disjoint_pages.py "$OUT/polished/alternating.npz" "$OUT/polished-lookup"
```

[Exact E1 trajectory and archive SHA](r35-e1-polish.json) ·
[Resulting exact resource, dirty and chemistry receipt](r35-e1-lookup.json).
