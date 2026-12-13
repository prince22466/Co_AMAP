# Re-entrant seam: one more unit in the band, no incumbent gain

**At width 8.902 the synthetic control fits 64, the exchange fits
65, and S13 already fits 70.** The exchange is sharp for the three
specified ranks of diamonds, not for arbitrary bands. Even with free
rank heights, the family below cannot reach 71.

## Same outer square, same six rows

Put W=8.902, B=W−6=2.902 and d=1/√2. Keep six rows above y=B, each
with eight upright units [i,i+1] × [B+j,B+j+1], for i=0…7, j=0…5.
Only the band [0,W] × [0,B] changes. All contacts may touch.

**Held.** Split the band at y=B/2, forbidding every unit from
straddling that line. In each half place eight upright units along
its lower wall. This gives 48+16=64 and the band count is sharp
even if the 16 units may rotate. In a chamber of height 1.451
the horizontal midline lies at distance at most .7255−w/2 from
any unit center, where c≥s≥0 are the folded cosine and sine of
its bearing and w=c+s. An upright uses one unit of midline.
For s>0 the chord at offset t has length
max(0,min(1/c,(w/2−|t|)/(cs))) by the four edges, hence here at
least min(1/c,(w−.7255)/(cs))≥1. Indeed
w−cs=w−(w²−1)/2≥√2−1/2>.7255 on [1,√2].
Disjoint interiors therefore permit at most floor(W)=8 per half.

**Exchange.** With no seam restriction use 45° unit squares, i.e.
L1 balls of radius d. In units of d their centers are

    y=3:  x=1,3,5,7,9,11
    y=2:  x=2,4,6,8,10
    y=1:  x=1,3,5,7,9,11

Each distinct pair has L1 distance at least 2d by parity. Their
extent is 12d by 4d, within W by B. All five middle squares cross
the old seam and nest between the end ranks. The top six also cross
slightly (2d<B/2<3d); the bottom six do not. The shared boundary at y=B separates the whole band from
the held 48. This gives **48+17=65**.

## Scope of the stop

Each horizontal rank of diamonds needs x spacing ≥2d and end
clearances ≥d, so it fits at most six. Adjacent ranks at the specified
levels differ in y by d and thus need at least d in x between any
two centers in their union. Twelve such units would require
11d+2d=13d>W. Two adjacent sixes are impossible, proving 17 is
sharp for these levels. Even freeing all three levels still gives
at most 48+3·6=66, below the requested 71. This last cap assumes
three horizontal ranks at 45° and the other 48 units fixed as above.

The pinned S13 scalar spans for 70 and 71 are 8.880960371555584 and
8.944071557570323. A **hypothetical** 71 at W+0.000001 would save
about .004993 directly. No such packing, score or submission is claimed.

## Replay

    sha256sum -c SHA256SUMS && python check.py | cmp - receipt.json
    python check.py ../../../s13_scalar_spans_only.csv | cmp - receipt.json

The standard-library replay verifies exact rank counts, all 136
internal diamond pairs, upright grid separation by rows and columns,
and cross-family separation via the band cut. The second command
optionally checks the scalar source. No source layouts or fitting.
