# n298: pay the two front transfers and their common return

**No score offer.** After removing just #127, a real 35-unit connected path changed all seven nominated separating faces and recovered all 298 pieces. Its nominal width, **17.82585415492315**, beat the separately cut version by .0006912051 but was **.0482541549 too wide** for 17.7776. Simply deleting #127 from the donor gives 17.793636991743124, already better than either. No 297-plus-seat claim and no further fitting. A transferable diagnostic below rules out these outer transfers with the specified nearby supports, not n298 in general.

## Contact selection, before reassembly

Only the owned n299 rows of submission_13.csv supply geometry. Its 184 exact axes, 55 large positive and 54 large negative tilts, and six smaller nonzero tilts are all charged. The slight negative #279 counts as nonzero. No target, published or supplemental coordinates are used; 17.77817459305204 is a scalar reference.

The target needs about .01604 of compression in both axes. The two positive-hand contacts #14–35 and #59–121 have a cardinal separator but lack .0306510 and .0215127 respectively on the facing oblique normal. The negative hand has corresponding gaps .0307559 and .0216145 at #262–280 and #207–230. At unchanged transverse height the first pair wants a leftward sweep and the second a corresponding upward sweep, both toward the throat. The transversely reachable edge choices, not small continuous rotations, motivated the following transfer.

Delete **only #127**, which contacts both #126 and #163 and also #157. Use this ordered path of near contacts in the donor, crossing via #136–164:

    14 36 45 82 59 57 55 53 51 47 56 84 90 125 136
    164 159 209 242 237 239 241 203 205 207 260 235 261 262

Close the six side branches #14–35, #59–121, #207–230, #262–280, #34–47, #237–272, selecting the alternate oblique normal in each. Change #136–164 from the first square's second axis to the second square's second axis, completing the linked 34-edge path plus branches. At each switch require the **old** signed projection to fall short by at least .002 and the **new** projection to contact. Both arms move: this is not a rigid reflected registration or a pair of solid slabs.

For each of two physical policies solve one explicit signed-support construction on the same labels, nominal bearings, centered shifts at most ±.12 in each coordinate and same linear width objective. The four support choices for i<j are the two axes of i then the two axes of j. Sign each toward j in the nominal picture. Keep the highest signed margin on non-transferred pairs within 1.95 and impose wall and unit-support inequalities. Farther pairs are separated even after 2√2·.12 relative movement. Require equality on the selected contacts and independently check the full SAT margin there, since an equality alone need not mean touch. Both policies use one deterministic linear solve, without random seeds or restarts.

* **Cut:** Both outer sets of transfers, 33 required active contacts in two components, but leave ≥.002 gap at #136–164 and #126–165 on their old supports. This separates these direct handoffs, not every possible mechanical connection through the surrounding bank.
* **Coupled:** All seven replacements and 34 required contacts. The direct #126–165 contact also closes without being prescribed. The worst absolute SAT gap on a nominated contact is 3.11e−14. All 298 centers move by >.0001 on at least one coordinate. The new #136–164 support loses .01107 on its old axis.

| Hard control | n | Nominal | Padded v20, representative |
|---|---:|---:|---:|
| Owned donor | 299 | 17.79363699174312 | 17.79364035047052 |
| Same removal, no movement | 298 | 17.79363699174312 | 17.79364035047052 |
| Cut | 298 | 17.82654536001635 | 17.82654872532542 |
| Coupled | 298 | 17.82585415492315 | 17.82585752009398 |

Contacts and the .002 face-transfer definitions refer to nominal geometry. Center dilation 1.0000002 plus a .000001 inset in lower-left coordinates protects the saved files; actual squares retain side one. Each 298 endpoint passes every one of 44,253 pair tests, walls, and the pinned decimal, Python, pandas default and pandas round-trip routes. Padded minimum gap >1.99e−7. Widths in file names round the box allowance, not the measurement.

## The stronger preflight: charge the same rotation and movement only once

The following are independently verified **conditional** lower bounds. They need no exact-contact equalities, no .002 old-face losses and no symmetry. They do need the designated signed separating faces in the specific tape, except where expressly freed. Unlisted pairs need not preserve any face, and unlisted labels may even be removed.

| Candidate force construction | Roles used | Certified lower width |
|---|---:|---:|
| Loose: approximate each mixed term separately when seeking forces | 167 | 17.764146393 |
| Shared-product lift (positive) | 83 | 17.781065581 |
| Shared-product lift (negative) | 83 | 17.780519040 |
| freeA: no diagonal bank ties | 78 | 17.780846463 |
| freeB: no diagonal bank ties | 71 | 17.780129864 |
| freeA: also free all upright–upright separating choices | 78 | 17.779257915 |
| freeB: also free all upright–upright separating choices | 71 | 17.778437005 |

Common position chart: raw decimal donor x,y minus 8.896818485889, independent ±.12 in each coordinate in a box centered at zero. Nominal angles are folded by π/2 for the high input branch. Each nonzero angle has independent ±.020 rad freedom, even #279. Nominal axes have ±.001 rad in the first five rows, ±.0003 rad in the final two. The loose row fails to exclude the goal; that is not evidence that a packing exists.

**Diagnosis.** The freeA certificate uses only one of the proposed replacements, #14–35; freeB uses only #262–280. Each proves a failure independently. The final two tests require only **19** and **15** distinct tilted–tilted or mixed pair faces, respectively, in addition to legal bank separation and wall constraints. The sets of labels share 17 upright seats but no tilted seat. Holding the bank within the last angular/motion chart, breaking other throat contacts alone cannot overcome these two bottlenecks. Neither result claims arbitrary changes to the other listed support directions are impossible.

### Rechecking the forces

Write x_i = p_i + u_i with p_i the stated reference center, |u_ia|≤R=.12, and angles θ_i + d_i with |d_i|≤A_i. For a selected face n of owner t oriented from i toward j, separation implies

    n(d_t)·(x_j−x_i) ≥ .5 + h(θ_i−θ_j+d_i−d_j),
    h(z)=(|cos z|+|sin z|)/2.

Use both globally valid minorants h_b=(cos z + b sin z)/2, b=±1. A weighted sum of the two branches can handle near-parallel pairs without choosing a differentiability side. Bound the Taylor remainder by .354(A_i+A_j)² because |h_b''|/2≤√2/4. The wall counterpart has .354 A_i². Rotate the unit normal using n(d)=n+d n' plus a remainder of norm at most d²/2. Keep the terms

    n·(x_j−x_i) + d_t n'·(p_j−p_i) + n'·(d_t u_j − d_t u_i).

The omitted normal remainder contributes at most

    (|p_j−p_i|_1 + 2.829R) A_t²/2.

The last product on a seat is **the same unknown across every incident pair with the same angle owner**. Introduce one variable for each tuple (angle owner, displaced seat, coordinate) and the four valid inequalities

    (A_t + e d_t)(R + f u_ja) ≥ 0,       e,f ∈ {−1,+1}.

These become linear in the shared product. The loose search instead allocates an independent bounded variable to every use. The force checker always combines like terms, even when re-evaluating the loose weights, so its reported loose floor can exceed the raw solver diagnostic. This comparison concerns the ability to certify a physical bottleneck, not improvements in count.

For freeA/B, omit bank corner-to-corner pairs with both nominal coordinate offsets >.7 in absolute value. For the last two rows recheck every remaining bank pair without retaining even the nominated face. Let t be the nominal transverse displacement magnitude plus 2R, l the longitudinal counterpart and a the upright angle radius. Since t+a·l<1 and the longitudinal sign cannot reverse (both checked per row), every legal separating axis must be nearly longitudinal. Its projection is at most the signed longitudinal displacement plus a·t and the required separation is at least one. Replace that row by the weaker necessary longitudinal bound 1−a·t. All mixed/oblique face rows remain as specified.

The floating solver proposes nonnegative multipliers only. The stored integer multipliers are rounded at scale 10¹². For each tape the verifier recomputes nominal coefficients with directed 10^−24 intervals, including π/2 folding and trigonometry from the pinned helper. Sum all inequalities first. The coefficient on width is half the total wall multiplier and must be positive. For any residual center coefficient F use upper bound F·p+R|F| componentwise; for remaining angle and mixed coefficients use A_t or A_t R times their absolute values. Deduct all analytic remainder allowances, divide by the positive width coefficient and round down to nanounits. No assertion depends on LP optimality.

Tape rows in receipt.json are:
* [i,wall,b,multiplier], walls right/left/top/bottom;
* [i,j,face,sign,b,multiplier] for f=0,1 on i or 2,3 on j;
* [t,j,coordinate,e,f,0,multiplier] for the shared product inequalities.

## Replay

From Co_Kaggle/g9:

    python -B -m autoresearch.temp8.dotty_1.astra63_recover298.run --verify
    python -B -m autoresearch.temp8.dotty_1.astra63_recover298.run

The first rechecks the supplied force tapes without optimization. The second regenerates the contact constructions, CSVs, audits, force proposals and receipt. Integer verification is the authority for each width bound. Inputs and verifier are pinned in run.py. One CPU thread, no random seed. Full run measured 12.074 process CPU seconds and 135,972 KiB peak RSS with process_time and Linux getrusage. Receipt SHA-256 ad016860f4e55d9116c7394685b102cc091dea59fdfba7c5b3c095514749a86c. All files are local controls only.


Large JSON evidence is stored with .xz suffix; the replay checks the original decompressed bytes.
