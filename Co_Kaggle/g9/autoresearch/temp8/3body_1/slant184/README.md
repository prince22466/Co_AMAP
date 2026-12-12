# Eleven full sloping bars leave at most 28 terminal seats, not 30

A legal **178** fits at W=879094/63029≈13.947453. With the specified
11 touching bars fixed, all remaining units together number at most
28, giving **at most 182**, not the target 184. This allows complete
replacement of the two ends, arbitrary orientations, centers and count
allocation, and a common transverse shift of the rigid band. It does
not bound a broken band, independently shifted rows, different bearings
of the core, or general n184 layouts.

The pinned n184 scalar is 14. A hypothetical 184 at W with width
multiplied by 1+10⁻⁷ would save between .0038737 and .0038738 directly.
The 178 check is wider than S13's n178 (13.846667192843503). No score
gain, layout input, production solve or upload.

## Exact generated control

Set (c,s)=(61971,11500)/63029, a unit vector with tan(θ/2)=23/250.
Write P=c+s, W=14c+s, S=W−P=13c and
V=−s(x−W/2)+c(y−W/2). Each core bar is 14 touching unit squares along
(c,s), with centers

    x=P/2+ic,   V=j+δ,    i=0,…,13,   j=−5,…,5.

Adjacent bars are separated by one in V. Each spans the entire host
width. Containment in y requires and suffices that
|δ|≤D=(c−s)S/2−5≈.11756, using the first and last centers. This is a
common translation, not a row-by-row phase. For δ=0 add two shorter
rows by the same formula: V=6 with i=0,…,8, and V=7 with i=0,…,2.
Their last indices are floor((PS/2−V)/(cs)). Add their central
reflections for the opposite end. The control is 154+2(9+3)=178.
Exact separating axes of the common bearing verify all 15,753 pairs
and 712 wall inequalities.

## Actual free regions, including the ends of the bars

Put H=PW/2−5.5. Every additional square must be wholly in one of

    lower right: s(W−x)+cy ≤ H+δ;
    upper left:  sx+c(W−y) ≤ H−δ,

within the physical box. In particular these are not independently
enlarged rectangles. For x∈[s,W−s] each bar's long faces span x,
and the bars fill −5.5+δ≤V≤5.5+δ. Any free center, at least .5 from
the walls, lies strictly above or below that band.

Consider a center below it. The lower support line has intercept
(H+δ−sW)/c≤.206 and slope s/c. Thus y≥.5 forces x>1.5. The square's
horizontal half-span is <1, so it remains wholly at x>s. The lowest
bar's bottom edge covers x∈[s,W]; a square crossing the line there
would enter the bar. Thus the whole square lies below the line.
Central reflection reverses δ and gives the other side. This justifies
using the supports even near the short end faces.

## Why crossing the old terminal rows cannot buy enough

At distances ℓ,2ℓ,3ℓ from each outer horizontal wall use the corresponding
terminal's interior horizontal chords, with ℓ=.914<√2−.5. Each unit
in that terminal contributes a total length of **at least one** across
the three lines, even if it straddles the original row boundary.

To see this, fold the entrant's own angle to cosine a and sine b with
a≥b≥0. Its vertical half-span is t=(a+b)/2, and
2t−ab≥√2−.5 since z−(z²−1)/2 decreases for z=a+b∈[1,√2].
Its center is at a wall distance between t and
(H+D)/c−.5<3ℓ. For b>0 the chord at distance d from that center is

    max(0, min(1/a, (t−d)/(ab))).

This follows by intersecting the two face strips. Before the first
line d≤ℓ−t, so that line gives ≥1. Between two lines either one already
gives one, or their sum is ≥(2t−ℓ)/(ab)≥1. For b=0 a nearest line
is strictly less than .5 away and cuts a full unit. Only interior
chords are needed, avoiding double counting coincident edges.

At level j the available lengths are at most
max(0,(H±δ−jℓc)/s). The first two levels occur on both sides because
H−D>2ℓc; only one third level can occur because H<3ℓc.
Summing, the opposing shifts cancel except at the last level:

    (4H−6ℓc)/s + (H+D−3ℓc)/s < 28.363.

Interior chords are disjoint, so only 28 additional units are possible
at most. This is an upper bound, not a claim that all 28 fit.

Replay `sha256sum -c checksums.txt` and
`python3 -B check.py ../../s13_scalar_spans_only.csv | cmp - receipt.json`.
Without the scalar argument the same geometric checks run independently.
All arithmetic comparisons use rational numbers and integer square roots.
