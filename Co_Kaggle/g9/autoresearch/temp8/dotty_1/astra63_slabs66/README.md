# n66 | a paid shared post between two independently phased slabs

**Result: stop this family.** Neither 66 nor a 65-plus-free-seat. The two
slabs buy a real post at the junction but lose more seats elsewhere.
No score change, and no implication for unrestricted n66.

Run from the G9 directory: `python -B -m autoresearch.temp8.dotty_1.astra63_slabs66.run`. Single process,
one BLAS thread. Regenerates all eight local checks, geometric counts, and
the continuous cover in receipt.json. Inputs are pinned; only n65 poses are
read. The n66 incumbent is a scalar 8.656854249492387, material gate
8.651854249492387. The narrower stretch tier is not opened.

## Construction and matched controls

Use nominal C=8.651848, (U,V)=(x+y-C,x-y)/sqrt(2). Read and verify the
40 upright/25 diamond owned n65, reconstruct the corner posts and centered
5-by-5 slab analytically. With shared post Q=(C-2.5,2.5), equivalently
(0,(C-5)/sqrt(2)), its near face in the rotated plane is
V=b+|U| with b=(C-6)/sqrt(2).

Cut the 5-by-5 through U=.5. Rebuild A (3 by 5) and B (2 by 5) as separate
edge-tiled rectangles with centers (-1.04,vA),(1.55,vB) and UV angles
a=.8°, d=-.4°, i.e. world bearings 44.2°,45.4°. Put the A face against
Q's near vertex, and B's upper left corner against Q's slanted face:

    vA=b−2.5/cos(a)−1.04 tan(a)                 = −.639626093364
    vB=b+1.55−3.5 cos(d)−1.5 sin(d)             = −.064303113546

Q therefore **actually touches both** nominal panels with SAT residuals
below 5e-16; their own closest pair clears by .045643567. The two shifts
are not one common translation. Until the phases change, the same Q overlaps
the two arms by .639564 and .045469 in the signed SAT test.

Anchor only the 3+2+1 corner triangles (24 units), leaving 17 outside roles.
The same return policy is used on all arms: nominate translated corner
staircase seats through rank five and maximize compatible axial returns.
Require Q whenever legal. Also test a mixed replacement with the same ten
bearings, all two-active-support intersections against the walls and the
49 anchors, and the same 30,000-node cap per query. Stop at an equally
large true mixed inventory, since the separate continuum bound rules out
anything larger. Mixed means an actual returned post is off axis beyond
the tilted panel inventory. The hard source is checked independently.

| Arm | Number of separately clear axial posts | Hard paid counts (core + others) | Free-angle upper, same 49 anchors |
|---|---:|---|---:|
| Centered intact | 40 | 25+40 | 65 |
| Split, vA=vB=0 | 40 | 25+40, also 26+39 | 65 |
| Intact translated to clear Q, vA=vB=b−2.5 | 43 | 25+39, also 26+38 | 64 |
| Linked, both faces active | 41 | 25+39, also 26+38 | 64 |

In the linked arm four nominal seats 14,50(Q),51,52 open but three old
seats 63,64,65 close. The apparent 41 posts have **two independent debts**:
9/52 and 14/47 are two disjoint bottom-row conflicts of .348152 each;
14/52 is a third conflict of .651848. Centers of the four seats in
order 9,52,14,47 are x=3.5,4.151848,4.5,5.151848 at y=.5. Keeping the
most compatible subset pays only 39 of 41 posts. IDs here index the
generated post catalogue, not the input rows.

Every proposed hard array has all 2016 or 2080 pair gaps and all walls
checked nominally and after padding centers only by factor 1+2e-7 and
offset (1e-6,1e-6). Eight controls passed Decimal, Python, pandas default,
and pandas round-trip under pinned v20. All non-source controls measure
8.651849530369597, with minimum signed separation over 1.99e-7.

## Independent continuous obstruction for the complete two-slider chart

This is stronger than the finite contact menu, but not a restriction on
all possible banks. Keep only the above **49 anchors** (24 posts, 15+10
unit panels), let both vA and vB independently cover **[−.7,0]**, and
even permit each of the 49 anchors to drift independently ±.004 in each
world coordinate and rotate ±.4° about its own center. Keep the world
origin fixed; allow walls as far out as 8.65686, beyond the incumbent.
All remaining units have completely unrestricted bearing and center.
No condition that Q survive, or that the anchors have valid mutual
contacts, is used for this upper bound. The four single-arm results also
receive the individual drift and spin allowance at their own nominal poses.

1. For a slider cell, each held unit contains a square with halfside .49
   at its nominal bearing and moving nominal center because
   .49(1+.4π/180)+.004 sqrt(2)<.5. Bound each slider displacement by its
   full interval projected on x,y, allowing its coordinates to vary separately.
2. Enumerate all remaining centers by width-1/k square cells and all
   bearings modulo π/2 by na bins. First use the .5-radius disk and walls;
   then any unit in an angular bin contains a proxy at the bin center with
   side 1/(cos ε+sin ε)−1e-8, ε=π/(4 na). A legal unit must have a proxy
   that can clear every smaller held square and all walls. In every SAT
   projection, give both centers the favorable support of their boxes.
3. Two cells can host simultaneous units only if the centers might reach
   unit distance and their proxies could separate by some axis of one
   or the other. Test both ways, allowing each axis to use the *smallest*
   projected span of all opposing retained angle bins. Keep every possible
   edge, erring toward extra edges, including at ties (1e-8 padding).
   One cell cannot hold two centers, since sqrt(2)/k<1.
4. Fold open neighborhoods only by inclusion, then explicitly recheck for
   each resulting color that its whole preimage has zero possible edges.
   Thus the number of colors upper-bounds all concurrent additional units,
   independent of menu, MILP status, or angular assignment. The anchor
   checks map each hard witness back to its own distinct colors.
5. The 7-by-7 independent slider cells initially use k=16,na=32. Split
   unresolved boxes along alternating sliders and refine. The checked
   64 leaves (max depth 3, k=32,na=64) cover area .49. Thirteen leaves
   allow at most 14 more, 27 at most 15, and 24 at most 16. Hence
   **49+16=65 maximum anywhere in this slider chart**; 65 is attained.
   At the linked and intact-Q anchors the cover has only 15 colors, tight
   at 64. No legal full-unit receiving pocket remains. These are conservative
   numerical geometry covers with explicit slack, not an exact-arithmetic
   theorem about arbitrary translations, rotations or redesigned corners.

