# n258: a phase jump in intact columns cannot save the extra seat

Use W=16.542, d=1/√2, u=d(x+y−W), v=d(y−x). In a corner T(r) uses
the upright grid at integer inward offsets i,j≥0, i+j<r. Take SW T4,
NE T3 and SE/NW T12. Add a 17×5 unit grid in u,v with center (.5d,0).
Its opposing supports need 4.5+17d and 13+5d; the wall test needs
.5+22d. All fit and give 10+6+156+85=257. A hypothetical 258 would
save .0013353 directly versus 16.5634480021. No such result.

Keep SW T4, NE T3 and SE/NW T11. At each of SE/NW allow any subset
of the next two original upright-grid ranks. Keep 17 intact u,v-axis
columns of width 1 and depth 5, free to translate independently.
Require each u interval inside [−(W−5)d,(W−4)d]. No assertion is
made for rotations, broken columns, other placements of the uprights,
or extending columns outside these support lines.

Every column straddles v=0. Indeed T11 tips at u=−10d,−8d,…,10d
give |v|≤(W−12)d plus the distance to the nearest tip between extremes.
Beyond, the box wall gives |v|≤(W−10)d<5. Thus the u intervals have
disjoint interiors and leave length L−17<.031 uncovered in the stated
support, L=(2W−9)d.

Set A=(W−13)d. A new NW rank-13 unit has center (2jd,A), j=−6,…,6.
The extreme j=−6 overlaps SW T4. Match each other one to the SE
rank-12 unit at ((2j−1)d,−A−d). Both are diamonds of L1 radius d in
u,v. If both are used, then for t=u−(2j−1)d between 0 and d the
free interval around v=0 is contained in

    [−A−t, A−t].

A column meeting this u range over length h needs 5≤2A−h, hence
h<.010. But the entire range lies in the support interval, and
17·.010+.031<d. The pair cannot coexist. The 12 matches are distinct;
reflecting v gives independent matches for the opposite flank. Thus
each added upright costs an old one and the control is sharp here.

Check all control walls and pairs, extreme conflicts, the finite matching
and exact inequalities with Python 3 and assertions enabled:

    sha256sum -c SHA256SUMS && python check.py | cmp - receipt.json
