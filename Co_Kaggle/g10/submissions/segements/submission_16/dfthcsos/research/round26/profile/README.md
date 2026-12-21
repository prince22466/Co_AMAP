# R26 FeMoCo geometry: metric-scaled profile and fitted-span transport

Only the original FeMoCo molecular target is used, with its unchanged
FCIDUMP, fixed symmetry / beta shifts, and chemical acceptance gates.
The R25 integrated b7 R33/B59/C28 seed
`592f96846c3eb8d1e8a2ae7c8eec126e6289cf3361dfb54f5fe459e70157a291`
has E2 0.238668829 Ha. It still fails the required 0.020 Ha E2 gate.
For this task the round cost ceiling is 691.621M, distinct from the
final 30× requirement. No complete verification score is claimed here.

## Metric-scaled variable projection and split lattice waves

For a fixed molecular residual with other groups removed, fit the
optimal positive rank-C block on the candidate group feature span.
Differentiate the profiled exact continuous chemistry loss in angle
coordinates. The periodic b7 regularizer is only a way to propose
new legal integer rotations. It never enters acceptance or the
molecular score. Scale each angle coordinate by a clipped inverse
quarter-power local packed-ray curvature proxy; this lets weaker
angles move rather than letting the largest local derivative dictate
all updates. Sweep physical groups in the fixed R25-style affinity
order with a deterministic exact line search on the b7 grid.

Test both single-amplitude trajectories and proposals with two
separate amplitudes for stronger versus weaker rows. The direction-to-
rounding alignment controls the row partition; exact unregularized
chemistry merit chooses the proposal. Accepted group updates are
monotone in true local chemistry loss. For each arm, run three
otherwise matched exact PSD-refit sweeps and the unchanged word
kernel on the final integer table.

| R25 seed reuse, 35 permitted local L-BFGS iterations | Exact E2 (Ha) | Relaxed fixed span floor (Ha) | Static held-one-body angle bill (T/pass) |
|---|---:|---:|---:|
| Frozen word table, matched projections/refits | 0.238014943 | 0.090431012 | 9,038 |
| Prior scalar profile with periodic strength 0.30 | 0.222636925 | 0.084228935 | 9,076 |
| Expanded wave proposals, no metric scale | 0.221642252 | 0.083958318 | 9,085 |
| New metric scale and split-wave proposals | **0.204249042** | 0.075443994 | 9,143 |

The new exact E2 is 8.26% below the prior scalar profile from the same
seed and 14.19% below the frozen control. The wider discrete search
evaluates more exact candidates than the prior scalar profile; compare
the equal-limit unscaled-wave ablation separately to isolate the metric's
contribution. Metric scaling lowers E2 by 7.85% against that ablation.
Two groups accepted actual two-amplitude updates. All
numerics are E2 word-level unless explicitly identified as an
independent unchanged word-and-circuit audit.

## Exact finite proposal ranking with fitted-span transport

Given the existing group feature span and a row slot to change, compute
the normalized dual direction that is orthogonal to the retained
physical rows. Rotate the fitted channel component along that direction
onto the new feasible corresponding normal. This parallel transport
within row replacement keeps the modeled channel coefficients in
a realizable span. It differs from keeping per-row coefficient
coordinates fixed after the physical row changes.

More precisely, if `q` is the old unit normal and `q'` the new unit
normal, the provisional channel factor update is
`X' = X + (X q) (q' - q)^T`. The rank-two/rank-one symmetric terms
of `X'^T X' - X^T X` give an analytic exact squared-error delta for
the transported feasible factor. Comparing provisional *fixed* row
coefficients uses the same candidate set and exact acceptance, but
ranks candidates by moving a feature ray at those frozen coefficients.
Rankings only select candidate order. Each combination is separately
refit and evaluated by the same true chemistry criterion, with no
acceptance proxy. The small test independently verifies feasibility 
and the energy delta.

On the 0.222636925 Ha scalar profile seed with otherwise matched
refit schedules, no geometry change ended at **0.222105971 Ha**.
The transported ranker ended at **0.214275022 Ha** and the
frozen-coordinate ranker with the same exact trials did slightly better
at **0.213724339 Ha**. Thus proposal transport correctly ranks physical
changes but is not a robust improvement over the cheaper existing
ranking at these search sizes. Both are worse than the independent
metric-scaled profiled wave continuation.

## Reproduction

Use the usual pinned tool environment and one OpenBLAS/OMP/Rayon
thread. Add the published R24 wide and multi-group helpers, R25 geometry
helpers, R21 decoded support helper and R18 low-rank helper directories
to the established Python import path. The audited candidate is
normalized by applying unchanged physical offset/refactor tools,
then emitting and testing the actual ANGLE words. No changes were
made to organizer code.

```sh
python test_span_transport.py
python "$R25_GEOMETRY/profiled_angles.py" "$S14" "$R25_INTEGRATED" "$OUT/plain" --steps 35 --penalties .30
python wave_profile.py "$S14" "$R25_INTEGRATED" "$OUT/wave" --steps 35
python wave_profile.py "$S14" "$R25_INTEGRATED" "$OUT/wave-control" --steps 35 --arms wave
python span_transport.py "$S14" "$OUT/plain/vp-0.3.npz" "$OUT/transport" --arms transport fixed none
python wave_profile.py "$S14" "$OUT/wave/metric.npz" "$OUT/continue" \
    --steps 75 --power .40 --span 7 --reverse --arms metric frozen
# Memory-light physical archive; independent exact word and circuit audits required.
python normalize_light.py "$OUT/wave/metric.npz" "$OUT/wave/receipt.json" metric "$OUT/wave-light"
bash audit_wave.sh "$OUT/wave/metric.npz" "$OUT/wave/receipt.json" metric "$OUT/wave-audit" \
    "$R24_CONTROLS" "$R24_WIDE" "$R25_GEOMETRY"
```

## Broader metric continuation

A second profiled sweep from the 0.204249042 Ha intermediate reverses
the same residual-affinity ordering, permits 75 local iterations,
expands the coordinate span from ±5 to ±7 bins, and increases the
metric power from 0.25 to 0.40. The final three refits are matched
to a frozen geometry comparator. Exact E2 is **0.177666384 Ha** versus
**0.203768179 Ha** frozen, a 12.81% matched reduction. Because order,
iteration budget, angle span and metric power all changed together,
this is an end-to-end continuation result, not a component ablation.
Relative to the R25 starting physical seed, E2 fell 25.56%.
Fixed-span relaxation still gives **0.065115027 Ha**, so further
coefficient-only refitting cannot achieve the 0.020 Ha E2 gate.
The held-one-body circuit pricing is **9,247 forward T/pass**.

For the physically prepared, unpolished continuation, the same
smoothed native offset objective and exact orthogonal channel rotate
yield effective normalization **53.028616**, raw lambda **333.205337**,
physical gap **4.246734 Ha**, and E1 **0.098561 Ha**. The complete fitted
word table has exact static resource pricing **9,238 T/pass**,
**25,455 total T**, scored Q391, peak ANGLE Q120. The **527.789M**
pre-rejection product is conditional; the prepared E1 and E2 both
fail their chemical gates. This is intentionally a physical input
for the separate E1 transfer work, not an accepted submission.
Reproducing the channel rotation changes the packed material Gram
by 1.08e-14 Ha and the one-body contraction by 6.03e-14 Ha; the
continuation's E2 is unchanged by that basis reorientation.

```sh
python normalize_light.py "$OUT/continue/metric.npz" "$OUT/continue/receipt.json" \
    metric "$OUT/continue-light"
```

Receipts: [initial metric/frozen](wave-receipt.json),
[unscaled wave control](wave-control-receipt.json),
[earlier scalar control](plain-receipt.json),
[fitted-span transport comparison](transport-receipt.json),
[broader continuation and frozen comparator](continuation-receipt.json),
[physical normalization](continuation-normalization.json).
