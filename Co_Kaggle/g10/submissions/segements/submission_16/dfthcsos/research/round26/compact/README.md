# Round 26: final 30× compact geometry controls

This lane uses the original fixed FeMoCo molecular chemistry data, the
unchanged verifier, and the Round 25 exact compact chart as its only
model input (SHA
`a89d5a213bc7879ea8da114c70cd848983de39abc3e6fe7bbd548aa0e82adb5c`).
It starts at R20/B31/C15 with b6 angles, 1.483440251 Ha word E2 and
1,226 lookup T/pass, peak ANGLE Q128. The figures below are individual
chemistry and resource tests, not official acceptance or scores.

## Physical regrouping with an invertible, free address-side map

Take the actual 696 input addresses in the fixed operator and all their
padded addresses. The first 76 are the separate one-body directions.
On the 10-bit address, control low-seven-bit CNOT translations by bits
7, 8 and 9. The first 76 are thus fixed pointwise. Bank 5 is the only
partial high bank; its 56 live entries comprise seven entire low-three
sub-banks. Require that its net translation touches only those three
low bits, so every padding address still maps to padding. This is an
involution; conjugating each ANGLE circuit by the same input CNOT
sequence implements the permuted exact word lookup while restoring the
address and workspace. No Toffoli/peak-width increase. The physically
decoded rows are reassigned to different local PSD groups, while the
union of all decoded quadratic row features is unchanged.

Screen 2,198 legal maps per shape by retained teacher weight covariance
and newly exposed positive molecular residual pair couplings. Include
several pure proxies, random controls and identity, then shortlist
14/13/10 actual three-sweep refits for the three sizes. Amplify only the
best physical map and identity with seven identical PSD refit sweeps
and the unchanged word kernel.

|Shape|Identity E2 (Ha)|Best nonidentity E2 (Ha)|Held exact lookup T/pass|Scenario cost at λ=52|
|---|---:|---:|---:|---:|
|R20/B31/C15|**1.481189**|1.491206|1,226|110.828M|
|R31/B20/C10|3.448342|**3.272841**|1,226|110.492M|
|R62/B10/C7|5.479583|**5.315420**|1,226|107.574M|

R31's translated candidate was physically emitted and passed all
81,920 isolated dirty/padding/XOR/undo checks. Other counts in
the table are held-price calculations for the same family,
not independent emissions. In these tests the 620-orbital union
does not change, so the **1.073588 Ha** arbitrary fixed-span floor
remains even before group PSD or rank restrictions. Translation
cannot solve E2 on this library. A dropped teacher correlation
is not automatically recovered by a different group partition:
adjusted row alignment improved both narrow variants but could
not compensate for fragmentation of their best source channels.

See [regrouping controls](address-regroup.json) and
[actual R31 emitted lookup](address-exact-r31.json).

## Replay

Use pinned `R25COMPACT` and its actually emitted exact circuit family
`R25LOOKUP`, unchanged `S14`, hydrated official FCIDUMP, and the
Round 25 compact original module imports. Add this directory and the
Round 24 multigroup/wide helpers and upstream imports used there.
Use one OpenBLAS/OMP/Rayon thread and fresh output paths.

```sh
python test_address.py
python address_regroup.py "$S14" "$R25COMPACT" "$OUT/regroup" \
    --trials 1700 --screen 3 --sweeps 7
python emit_address.py "$R25COMPACT" "$R25LOOKUP" \
    "$OUT/regroup/R31-affine-1386.npz" "$OUT/regroup/receipt.json" "$OUT/exact-r31"
```

## Compiler-priced alignment of the better dense teacher

The R25 unrestricted orbitals already gave 1.253315 Ha on the same
shape, but missed the 30× resource budget. Run a globally coordinated
slot assignment without changing any molecular channel: alternate
low-address bit templates and an optional independent high-address XOR
template, then solve the minimum-Hamming assignment **within each
complete physical group**. Apply the same permutation to each group's
coefficient rows, and assert all packed channel matrices are unchanged.
Test six windows/programs against the identical original table.

Some slot-template errors improve through alignment, but **all seven**
best static quotient layouts remain at exactly **3,053 T/pass, J7,
peak ANGLE Q122**. The resulting 180.336M scenario at λ=52 is still
162.254M at the optimistic physical λ floor, above 111.853M. This
rejects this specific slot-alignment strategy; it does not lower-bound
every circuit or every permutation. No full chemistry/lookup accuracy
pass is claimed for a known resource miss.

```sh
python dense_alignment.py "$R25DENSE" "$OUT/dense-alignment"
```

[Dense alignment receipt and frozen tensor invariance](dense-alignment.json).

## Physical Givens chart changes with the *entire* lookup table frozen

Reassign an existing leaf-edge's parent to a coordinate that already
exists earlier in the actual Givens sequence. Select proposals using
feasible parent amplitudes and a fixed rank-380 molecular target sketch
whose **measured full error is 0.005233 Ha**. Unlike merely re-encoding
existing orbitals within a different tree, this uses the same angle words
on a meaningfully different chart, moving the underlying encoded rays.
Test single and paired rewirings with identical coefficient refit effort.
Nothing about the verifier or printed word table changes.

384 single proposals produced a two-body change. None of those also
preserved all one-body directions, even with exact comparison (a
physical one-body consequence of changing the chart is separate from
the unchanged lookup circuit). A short list of eight survivors after
screening produced full unchanged word-kernel E2 ≥ **1.714727 Ha** versus
**1.478921 Ha** for the frozen tree with the same seven PSD refits.
The best survivor changed six decoded two-body and two one-body rows.
This specific type of parent rewiring did not find useful movement;
it does not rule out broader coupled reparameterizations. Exact
circuit price is inherited because every integer angle word is identical;
the changed orbital geometry is not treated as an acceptance pass.

```sh
python tree_rewire.py "$S14" "$R25COMPACT" "$OUT/tree-rewire" --steps 7 --screen 8
```

[Full word-checked tree alternatives](frozen-tree-rewire.json).

## Exchange one bit of precision for new resource headroom

There are just 144 odd integer angle words among the seed's 620
two-body rows. Re-encode to b5 via simple floor, or select each row
from 13 nearby floor/ceil/nearest/stochastic target solutions by its
physical projector overlap. Optimize identical PSD coefficient sweeps
on the exact decoded packed target. The b5 physical nearest choice
reaches **1.488922 Ha** versus **1.492373 Ha** floor and the **1.478921 Ha**
seven-sweep b6 fixed control. C18 adds only 0.000041 Ha and C21 adds
essentially no additional chemistry in this geometry, so allocate the
new budget to new rays rather than coefficients.

The unchanged word evaluator independently confirms **1.488922 Ha** on
the selected b5 candidate. Two iteratively rebased J8 layouts and their
mixed manifests all pass 81,920 isolated dirty/padding/XOR/undo checks.
The mixed exact price is **1,198 T/pass, peak ANGLE Q120, scored Q373**.
This gives a **101.596M** λ=52 scenario, now **264 T/pass** of resource
headroom compared to **25 T/pass** on the R25 b6 candidate. This is
a tradeoff at a fixed comparison normalization, not an actual
normalized score or a chemistry improvement. The separate physical
one-body direction is not an accepted gate on this model.

```sh
python budget_precision.py "$S14" "$R25COMPACT" "$OUT/precision" --steps 7
for L in 5 6; do
  FEMOCO_BASIS_PASSES=4 python iterated_basis.py "$OUT/precision/projector_b5-C15.npz" \
      "$OUT/b5-l${L}" --j 8 --low "$L" --order 3 --check
done
python mix_layouts.py "$OUT/precision/projector_b5-C15.npz" "$OUT/b5-mixed" "$OUT/b5-l5" "$OUT/b5-l6"
```

[Paired precision/capacity controls](precision-controls.json) ·
[Mixed exact b5 circuit receipt](b5-exact-mixed.json).

## Spend the five-bit budget on actual new orbitals

Start both arms from the identical physically nearest b5 version.
For each of two forward/reverse sweeps use exact local grouped PSD
refits. In the geometry arm propose b5 rays on three bounded
interpolations toward the previously computed original dense FeMoCo
teacher; prioritize directions outside the current group, then check
the complete molecular loss reduction in the exact local fit. Admit
a move only if static per-batch compiler-based pricing stays under
the full 111.853M λ=52 scenario, including prep; run the independent
emitted lookup and dirty checking on the result.

Seven accepted physical edits over five groups lower decoded E2 from
**1.488236 Ha** matched frozen to **1.477489 Ha**. The all-group packed
span lower bound also drops from **1.078720 to 1.064105 Ha**. The
conservative in-loop compiler was re-emitted at 1,459 T/pass,
peak ANGLE Q120/scored Q373, passing all 81,920 isolated lookup checks.
Its **111.721M** scenario at λ=52 is under 111.853M with only 3 T/pass
of room before more advanced compilation; no official score or
0.020 Ha E2 pass. Only the equal-effort b5 comparison is the controlled
effect; the earlier b6 trial differs in representation/work.

```sh
python b5_reinvest.py "$S14" "$OUT/precision/projector_b5-C15.npz" \
    "$R25DENSE" "$OUT/reinvest" --steps 2
```

[Priced per-group acceptance, frozen control, and exact lookup](b5-reinvestment.json).

### Reprice the enriched geometry rather than surrender the recovered margin

The same exact enriched candidate, SHA
`d38bf9ed0a7c394d507301bcab1be57574b8da6895b356937a7b77dfc54c1d0c`,
reaches **1,246 T/pass / peak ANGLE Q120**, scored Q373, by exact
iterated-basis per-batch composition. The unchanged molecular word
kernel gives **E2 1.477489253 Ha**; it agrees with the independently
computed decoded packed chemistry in the paired refit. Three exact
layout replays (L5, L6, and their mix) each pass all **81,920**
dirty/padding/XOR/undo checks. The measured resources imply
**103.458264M** in the control scenario at λ=52, still **216
T/pass** of scenario headroom. The candidate cannot be accepted
on E2. This headroom is a better lead for the next compact geometry
co-design than additional compiler tuning on the already-bad frozen
b6 or this unchanged dictionary.

Use the same iterated-basis commands as above with
`$OUT/reinvest/exchange.npz` in place of the b5 coarse archive and
distinct output directories.

[Final enriched exact mixed lookup and unchanged word E2](b5-enriched-exact.json).
