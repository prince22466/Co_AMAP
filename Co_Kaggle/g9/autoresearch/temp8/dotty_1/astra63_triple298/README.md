# n298 | Three labels out, two back: the common host fails first

**No score or submission.** In this registered n299 → 298 test, none of
the 15 #127 triples or 15 matched controls can keep even their 296 original
units inside W=17.7776 or W=17.7780. Two fresh, completely free units
cannot cure a contradiction among those kept. No optimization of the
returning units is warranted at either threshold. A fully paid test at
a *wider* side makes sure the procedure does accept real simultaneous
returns.

## Paired design and scope

Rebuild the 33 guarded support packets in the sibling
`astra63_recoverbound298` from its checked tapes. The packets leave
35,004 out of C(299,3) erasures by incidence alone. Take **all 15**
containing #127. For each, substitute #126, the closest same-bearing
role having exactly the same 33 incidence bits. All 15 matches also
pass the preceding incidence filter. IDs are zero-based. The union of
the 30 released triples contains only 20 labels, so use one common
host test excluding all 20 at once. This gives both arms identical
constraints and budget, not individual comparisons of fitted outcomes.
The prior double-erasure negative #63+#215 is excluded in the same way.

The chart anchors subtract 8.89681849 from each decimal coordinate of
the owned n299 in submission_13.csv, and fold source bearings above
0.8 radians down by π/2. Every retained tile is a full unit square
allowed its own ±0.12 shift separately on x and y, and its own angular
shift in the stated interval. All contacts may change. The box is
centered at zero. No n298 poses, outside geometry, mirroring, fixed
grain sleeves, or previous seven-transfer requirements.

| Angle radius | Retained union actually needed | #14 oblique face 3 | #35 near-vertical face 7 | Old survivors excluded |
|---|---:|---:|---:|---:|
| 0.0005 rad | 54 | ≥17.791600170440 | ≥17.780261585532 | 18,311 |
| 0.0009 rad | 71 | ≥17.789510139504 | ≥17.778234955674 | 15,465 |

The lower bound is the lesser of the two faces. Both bounds exceed
17.77817459305204 (S13 scalar only). The extra coverage count is a
**read-only incidence tally** over the prior necessary list; there is
no second fit or proof search per remaining triple. The stronger
motion guard covers a subset of the first list. Thus **16,693 old
survivors remain untreated by these two tapes**. The result is not a
general n298 or three-erasure impossibility. For a different method
to escape the first tape, a label in its 54-role union must leave the
chart or be released. Merely moving #126 or #127 further cannot suffice.

## Why carrying an angle across contacts matters

The relaxed 1,456 common support rows allow even all 299 labels at
17.7776. The saved integer displacement-and-angle trial clears every
one by ≥0.000059931695, yet fails a necessary inequality for *each*
possible face of #14→35 by at least 0.075090455367 and 0.042388174904.
The primal is not geometry. Split this pair explicitly. It has only
two possible signed axes after checking all eight at each radius.
Every other used pair gets a lower bound common to all surviving
actual signed axes. We don't select the old face by fiat.

For the second radius, charging a separate copy of the spin budget on
every row of the very same face-7 multiplier tape proves only
17.776803689870, insufficient. Charging each angle once after summing
its signed coefficients gives 17.778234955674. This is a fixed-tape
ablation, not an optimality claim about the weaker relaxation.

For pair i,j write D = q_j − q_i, d = e_j − e_i; e are displacements,
a are anchored angles and z the angular changes. Let n be a signed
nominal separating normal owned by t in {i,j}, m its quarter-turn.
For γ in [−1,1], put f(u)=(cos u + γ sin u)/2 and u=a_i−a_j.
This underestimates the exact half-projection on the other square.
A necessary inequality is

    n·d + (m·D) z_t − f'(u)(z_i−z_j)
      ≥ 1/2 + f(u) − n·D − E
    E = 2δρ ||n||₁ + (||D||₁ + 2.829δ) ρ²/2 + .354(2ρ)²

with δ=.12 and ρ the angular radius. The first term bounds the omitted
mixed displacement; the second bounds the rotation-vector remainder;
the third bounds Taylor error for f since |f''|≤√2/2. At similar
bearings, choosing γ near ±m·D according to ownership aligns the
linear angle coefficients for the competing faces. The verifier
uses the two endpoint signs and an interior rational choice. Every
γ is independently legal in the indicated range.

For the desired projection p·d + g_i z_i + g_j z_j, multiply the
face inequality by λ≥0 and subtract 2δ||p−λn||₁ and ρ times the L1
mismatch in angle coefficients. Take the best valid lower bound per
face including the earlier angle-free one, then the minimum over
faces unless the branch explicitly fixes #14→35. The wall counterpart
uses f with the two signs, one angular coefficient and remainder
.354ρ². The point-cloud convex hull and SciPy LP only propose
directions and multipliers, never certify anything.

In the integer replay, sum nonnegative tape weights times the
directed lower bounds. Subtract δ times the L1 norm of the net
displacement coefficients and ρ times the L1 norm of the **net**
angle coefficients. Twice the remaining positive surplus divided by
the sum of wall weights is a certified width increment over 17.7776.
Directed intervals use scale 10²⁴; entered coefficients, displacements
and multipliers use denominator 10¹¹. The checker verifies both
branch identities and that no dropped label entered a force sum.
The sparse proof is extracted by greedily omitting unused roles
and trying frequent incident labels first, keeping a two-face margin
above 17.7782 in discovery. It need not have the fewest labels.

## Widened, paid positive controls

For #92/#127/#166 remove three units, then pay back #127 translated
by 0.20 along its own first axis and #92 translated up by .008, on
the same 296-pose host. #127 moves beyond the .12 x guard, as allowed
for a payer. For #92/#126/#166 the kept #127 slides 0.10 along its
first axis (x displacement <.090); pay #126 at its old center and #92
up by .008. Both end with #166 deleted. Each 296 host and 298 paid
control, plus the 299 source, passes all walls and unordered pairs
(43,660/44,253/44,551) and decimal, Python, pandas-default, and
pandas-round-trip v20 paths after center-only padding. Paid width
17.79364035047052 is **worse**, not a narrower n298. CSV order is
kept IDs ascending followed by both payers in the stated order.

## Replay

From temp8 with the pinned sibling verifier assets available:

    python -B -m autoresearch.temp8.dotty_1.astra63_triple298.run --verify
    python -B -m autoresearch.temp8.dotty_1.astra63_triple298.run

The first rechecks the angular tapes, trial and witness digests
without LP solves; the second regenerates all witnesses with actual
four-reader checks and repeats discovery. No random draws, seed null.
One thread, 4.108 CPU seconds and peak 127,972 KiB for the regenerated
packet; verification 1.870 CPU seconds and 125,024 KiB. Receipt SHA256
`86ec69233accc4aa470c730a6f0ad9c74bef50fffe29d1ffd2d27e8966872b13`.


Large JSON evidence is stored with .xz suffix; the replay checks the original decompressed bytes.
