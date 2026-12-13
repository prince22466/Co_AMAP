# n66 | transfer two rational teeth into an L-collar

**Stop: hard 65 versus hard 65, not a 66.** This is a new physical
interdigitation, but no gain versus the plain return. The earlier uncut
50+15 frame is a narrower 65 than either. No stroke on the compact target,
no fit, no submission.

Run `python -B -m autoresearch.temp8.dotty_1.astra63_collar66.run` from the G9 directory. Local, single
thread. Rebuilds the four hard arrays, all nominal and padded wall/SAT tests,
four v20 readers per array, and a geometry cover over the live elbow.

## Exact inventory, construction and control

Only owned n50 was read, normalized to the lower left. L=7.571428571428577,
34 upright and all sixteen at +atan(3/4) = 36.86989765° modulo 90. Neither
the n65 nor n66 pose was used. Material W=8.651854249492387; the 66 incumbent
8.656854249492387 is a scalar only.

Take nominal C=8.651848. Removing the donor's outer right and top posts
(x>L−1 or y>L−1) costs rows 6,7,8,9,27,28,29,30,32,33,37,40,42, leaving
37 real units including all 16 obliques. Need **29** paid returns. Simply
adding 8 posts along each exposed edge doesn't work: if both ranks have
eight, their last centers at (7.5,C−.5) and (C−.5,7.5) are only
sqrt(2)(C−8)<1 apart (even the inscribed disks collide).

Build two collar arms, each two seats wide, with 22 lead units:
six outer and six inner at top, six outer and four inner at right.
The outer rank sits C−.5 from the opposite wall, inner rank L−.5. Run the
four inner-right seats at y=.5+j. **Solve the phase of the other 18 from
the shared turn**, not independently. Seven additional seats are needed,
including any displaced knees.

Matched rule: angle t=0 for plain and t=atan(3/4) for linked, one exact
construction each, no iterative solver. Let h=(cos t+sin t)/2, m=C−h,
k=m−.5−h. Set the three moving runs' longitudinal starts at .5+(k−6.5).
Set six elbow units A..F (output IDs 59..64) by

    A = (C−1−h, y, t)                  D = (k, z+2, 0)
    B = (C−1.5, z, 0)                  E = (C−.5, k, 0)
    C' = (k, z+1, 0)                   F = (m, m, t)

Here z=y+.5+h. y comes from actual contact with donor #44, using its
normal (.8,.6) and projected half-length sum
(1+cos(a−t)+sin(a−t))/2, a=atan(3/4). The linked A projects into the
old donor at (6.951848,4.881663); F caps both arms at (7.951848,7.951848).
The new hard cycle B→C'→D→F→E→B around the elbow transfers E from its
old C' support to B. The old 18 lead positions shift by .4, phase .651848
to .251848; donor #44, a right post and two top posts make true contacts
to the new key. This is not a translated frame. One angular role moved
inward, one took over the external bend. All nominal relations tested.

For this **particular** linked contact chain even making space elsewhere
doesn't remove the height cost. A must stay x≤C−1.7 behind a right post,
so .8(C−1.7−x44)+.6(y−y44)≥1 is necessary on the chosen #44 face. B,C',D
plus top wall require y+3.7≤C. Together C≥6337/735≈8.62176870748 for the
nominal anchored chain. This does not bind arbitrary elbow replacements.

| Hard layout | Axial + tilted | Count | Side after clearance pad |
|---|---:|---:|---:|
| Original donor | 34+16 | 50 | 7.571429885714291 |
| Uncut donor and ordinary 7+8 border | 49+16 | 65 | 8.571430085714288 |
| Plain 22+6 paid | 49+16 | 65 | 8.651849530369597 |
| Linked 22+6 paid | 47+18 | 65 | 8.651849530369597 |

All sides remain one. Only centers are dilated (×1.0000002,+.000001).
Direct checks covered 1225/2080 pairs and walls before/after. Minimum
padded SAT gap >1.99e−7. Decimal, Python, pandas default and pandas
round-trip all pass the pinned v20 checker.

## Why no seventh elbow seat

Do **not** freeze the six-unit elbow, its bearings, or its supports.
This independent conservative cover retains the 37 donor units plus
the 22 lead ranks and allows any additional unit anywhere through
width 8.65686. The lead units can slide independently up to .655 along
their own run, from the .5+j starts, and .081 transversely (outer inward,
inner outward). All 59 anchors can additionally move ±.004 in x and y and
spin ±.4° individually. No contact or nonoverlap among them is required
for the upper bound. This is a restricted collar family, not a global
proof for n66; in particular a wholesale replacement of the 22 leads
would not be covered.

- Each moving anchor still contains a square of halfside .49 oriented as
  before the independent spin, since .49(1+.4π/180)+.004 sqrt(2)<.5.
  Give its center its full rectangular run uncertainty.
- Free squares: cover every center by 1/32 cells in the whole box and
  every angle modulo 90° by 80 intervals. At angle-bin center use an
  inscribed proxy of side 1/(cos ε+sin ε)−1e−8, ε=π/320. Test walls,
  disks and all SAT supports against the retained proxies with favorable
  projected displacements for each test.
- Distinct free squares must occupy distinct cells, be at least one
  center-distance apart and have some separating axis of one proxy.
  Include all possible pairs, giving each pair favorable cell shifts
  and minimum projection of any allowed opposing angle at that cell.
  All pruning uses outward numerical guards. 170,799 center-angle
  options remain in 3191 cells.
- Open-neighborhood inclusion reduces the possible-coexistence graph
  3191→742→134→55→17→8→6. The code **rechecks** the six color classes
  of the original graph (sizes 285,256,852,755,325,718) for zero internal
  edges. At most one new unit per class. Both hard completions occupy
  the six colors in the same order [0,1,4,2,5,3].

Thus 37+22+6=65 is tight in this chart. No full-size receiving seat, no
gain from changing the local support cycle, and no score claim.

