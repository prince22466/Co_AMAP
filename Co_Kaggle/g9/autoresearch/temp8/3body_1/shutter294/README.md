# The n294 contact cliff: two outer ranks cannot stay beyond the spine

**At side 17.640 the specified construction holds at most 288.** At
12+8/√2 = 17.656854… all 294 fit. This is a geometric test, not an
optimizer, submission, or v20 score. The wider side ties the n294
scalar to displayed precision. No incumbent coordinates are used.

## Count and scope

Write d = 1/√2, u=d(x+y−W), v=d(y−x) in [0,W]². From SW and NE
take upright corner grids T6, and from NW and SE take T11. In inward
wall coordinates Tm consists of [i,i+1] × [j,j+1], for i,j ≥ 0 integers
with i+j<m. This gives 2·21+2·66=174. Center a u,v-aligned 15 by 6
unit grid at u=v=0. This spine and the four banks account for 264.

At the wider side add two 15-unit outer ranks, making a 15 by 8 grid.
Its wall check is 23d≤W and its bank checks are 7+15d≤W and
12+8d≤W. The checker verifies every wall and pair of this whole 294
and, separately, every wall and pair of the 264 base at 17.640.
It uses exact signs in Q(√2), including all equalities.

At 17.640 keep the 264. Seek arbitrary unit squares at arbitrary
angles in **either v≥3 or v≤−3**, the two closed exterior halfplanes
of the spine's long faces. A square must lie wholly in one halfplane;
u is unrestricted inside the host, even beyond either end of the
spine. This is stronger than merely not overlapping the finite spine.
The upper bound does not cover straddling a face extension, moving the
spine or banks, changing the core, or general n294.

## Every return must cross the narrow crest line

Consider v≥3 and let H=(W−12)d, h=H−3. On v=H the upper NW bank
has 11 tips at u=j√2, j=−5…5. Indeed its staircase consists of the
rectangles [0,i] × [W−(12−i),W], i=1…11. Inside the host each
rectangle is just v≥H+|u−(2i−12)d|. The host bound in this region
is v≤Wd−|u| = H+6√2−|u|. Therefore all free points (including
contacts) satisfy v≤H+d: distance to the nearest tip is ≤d in
between tips, and the two tails use the minimum of the distances
to their extreme tip and to u=±6√2.

Let c≥s≥0 be a square's folded direction cosines, c²+s²=1, and
w=c+s its v span. Its lowest v coordinate m obeys

    3 ≤ m ≤ H+d−w < H,     m+w ≥ 4 > H.

Thus v=H cuts its interior. The open chord lies in one of 12
intervals of width √2 between consecutive tips and host endpoints:
a tip cannot be interior to a square, since an open disk there also
meets the bank interior. Neighboring chords may only touch.

## Each chord uses more than half a tip interval

Set q=H−m. Since q≥w−d≥s and q≤h<1, the chord has length 1/c
for s≤q≤c; if q>c it is (w−q)/(cs) by the two linear boundary
slopes of the upper taper. The latter case has s>0, and gives

    (w−q)/(cs) ≥ 2(w−h)/(w²−1) ≥ 2(√2−h) > .852 > d.

The middle inequality holds because the derivative has sign
−[(w−h)²+1−h²] for 1<w≤√2. The plateau case gives at least 1,
also covering s=0. So each interval accommodates at most one unit:
at most 12 above, and by reflection 12 below. Total ≤264+24=288;
this is an upper bound, not a 288 witness.

**Why not at equality?** At the wider side H=4, v=H need not cross
the interior: it can coincide with the entire outside edge of each
returned grid square. A bank tip may touch that edge away from its
endpoints, so the 12-interval argument no longer applies.

Replay with standard Python 3 and assertions enabled:

    sha256sum -c SHA256SUMS && python check.py | cmp - receipt.json
