# n69: paid two-level terminal lap from a cropped n86, no gain

The unchanged control, straight-column reallocation and terminal lap all
have **68** real units. Each passes all 2,278 pair checks, walls, and
decimal, Python, pandas default and pandas round-trip v20 routes at
8.820539317764702. This is not a new n68 result: the owned incumbent
is 8.798795237218288. No n69 candidate, score or upload.

From Co_Kaggle/g9:

    python -B -Wignore -m autoresearch.temp8.dotty_1.astra63_terminal69.run /tmp/replay69
    for f in first.json classes.txt receipt.json; do
        cmp autoresearch/temp8/dotty_1/astra63_terminal69/$f /tmp/replay69/$f || exit 1
    done

## Frozen control and physical intervention

Only owned n86 from the pinned S13 is read. Labels 0–85 retain zero-based
input indices. Translate by (+5.840267703748375,+3.6402677037483735).
With C=8.820535407497 retain whole squares in [0,C−1]×[0,C] to 1e-10
and append #86–93 upright at (C−.5,j+.5), j=0..7. The result is 60+8
with 19 tilted. Normalize bearings modulo 90 degrees. Minimum raw SAT
clearance is zero. For all three arms use the same positive padding:
multiply centers by 1.0000005 and add 1e-6 to each coordinate. Never
scale a side. The first receipt, checked before the reallocation,
pins the legal control. Minimum clearance exceeds 4.99e-7.

The lower terminal has tilted #82 at the root and #81 above it against
the two lower column squares. Free these four roles, preserving the
other 64. Turn #82 upright, and re-seat both inner units on the two
outward normals of the still-tilted #80. Let #80 have center (x,y),
bearing a, c=cos(a), s=sin(a), h=(1+c+s)/2. Put b=.5, and put t one
unit below the lower of #79 and #48. The new inner x coordinates are

    xb=x+(h-c*(y-b))/s    for #82 at height b
    xt=x+(h-s*(t-y))/c    for #81 at height t.

Both physical treatments have exactly the same four labels, same
50 upright + 18 tilted bill, one analytic construction and no fits.

    role    straight x      lapped x        y in both
    #82     6.89200198      6.89200198       .5
    #81     7.17382335      7.17382335      2.32053541
    #86     8.32053541      7.89200198       .5
    #87     8.32053541      8.17382335      1.5

The straight version leaves all eight column centers unchanged.
The lap puts #86 and #87 one horizontal pitch from the newly seated
inner partners while retaining their vertical pitch. The column squares
now protrude .42853343 and .14671205 across the old x=C−1 cut into
the crop. These are footprint crossings, not center or label swaps.
No ninth upright in the column is assumed.

## Independent four-for-five rejection

At width 8.8272, above both the incumbent and material thresholds,
delete all four roles. Allow any replacements at any positions and
bearings, not just the specific stepped construction. Each of the
other 64 can also drift ±.025 independently per coordinate and spin
±1.5° about its guarded pose. Each contains the original-orientation
proxy of half-side .45 since

    .45*(1+1.5*pi/180) + .025*sqrt(2) < .5.

Cover the entire square with 1/32 center cells and 64 orientation bins
modulo 90°. The initial disk test uses the cell circumradius. Each
angle bin of half-width a has a common rotated inner proxy of side
1/(cos(a)+sin(a))−1e-8. Retain all cells not ruled out by the two
walls and all four SAT projections against each proxy. Grant favorable
cell displacement independently for every normal. Geometry uses
outward-guarded floating arithmetic; it is not an interval proof over
different anchor layouts.

There are 64,397 surviving center/angle cells in 1,710 spatial cells.
Two unit centers cannot share one cell. Graph edges mean possible
coexistence. A pair needs distance at least one, allowing displacement
of 1/32 on each relative coordinate. At large distances (possible
distance >=sqrt(2)) keep the edge without a further test. Otherwise,
for each surviving owner orientation allow its most favorable
projection and the least opposing support over all angle choices of
its partner. Keep an edge if either owner may separate the pair.
Actual simultaneous placements therefore require a clique.

Mapping each open neighborhood contained in another to the latter
preserves edges, shrinking 1,710 -> 123 -> 9 -> 4. Independently,
classes.txt gives floor(32x), floor(32y), color and the replay checks
that **every original color class has zero internal edges**. Thus only
four additions can fit. Each verified physical arm fills the four
classes once (3,2,0,1 for #81,#82,#86,#87). The scoped bound of
64+4=68 is tight. Any larger reallocation outside these pose windows
is a different test. No fifth-seat fit was justified.

