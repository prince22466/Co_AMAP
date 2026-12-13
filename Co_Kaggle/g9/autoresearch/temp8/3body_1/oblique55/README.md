# Two no-crossing cuts at width 7.911: the extra slot vanishes

At W=7.911 consider the closed square [0,W]² and the two partitions
below. Every unit square may rotate and move but must be **wholly**
on one side of the chosen cut. Touching is allowed; interiors are disjoint.

* Held: x=3.957, leaving a right width of 3.954.
* Exchange: x=3.952+0.010·y/W. The two sides lie in enclosing rectangles
  of widths 3.962 and 3.959. Using these larger rectangles separately
  is a relaxation, not an assertion that both maxima fit simultaneously.

The elementary line test caps the held sides at 27+27 and the exchange
at 28+27. A spacing test removes the apparent 28th slot. **Both cuts
permit at most 54.** This does not construct 54 or bound an unpartitioned
box, other cuts, or units straddling a cut.

**Controls are synthetic.** At the smallest width 3.949 either side
can contain two stacked 3.877084-square envelopes. Using the n11 scalar
as an envelope budget, that accounts for 4×11=44, not an actual replay
of the n11 layouts. The unsplit grid already fits 49. For context the
S13 n54 and n55 scalar spans are 7.846667192843496 and 7.945771007503920.
A hypothetical n55 at W+0.000001 would save about .004688 directly;
the cut test supplies no candidate or score change.

## Lines in one host

Let A be the width of the enclosing rectangle, p=A/4. Use three
vertical lines x=p,2p,3p in local coordinates. Their total available
length is 3W=23.733. Charge each square the lengths of its open chords
on these lines. For folded bearing c=cos θ≥s=sin θ≥0 let w=c+s.
An upright costs at least 1 since p<1. For a tilt, the vertical chord
at absolute offset t from its center is

    max(0, min(1/c, (w/2−t)/(cs))).

Indeed the supporting edge pairs give a central plateau and two linear
tapers. One can include x=0,A at zero cost (a tilted square touches a
wall only at a vertex). The two consecutive lines bracketing the center
have offsets summing to p. A plateau costs at least 1; otherwise adding
the two nonnegative tapers costs at least (w−p)/(cs), even if one is
absent. For 1<w≤√2 the expression 2(w−p)/(w²−1) decreases
(derivative sign −[(w−p)²+1−p²]). The minimum is 2(√2−p)<1 here.
Floors of 3W divided by these charges are the elementary caps above.

## Why 28 cannot fit the exchange's wider side

For A=3.962, p=.9905, the charge exceeds .847426 since √2>1.414213.
Call a square *cheap* if its charge is below .85.

1. Cheap implies w>1.407 by the decreasing charge bound evaluated
   at 1.407. Thus c<.775: c+√(1−c²) decreases for c≥1/√2, and
   .775+√(1−.775²)<1.407.
2. Every line is at distance greater than w/2−.85cs from a cheap
   center, or its chord alone costs at least .85. This expression
   is (w−.85(w²−1))/2, decreasing for w>1.407, so it is at least
   1/√2−.425>.2821. The centers also have wall inset w/2>.7035.
   This leaves two outer x windows each narrower than
   p−.2821−.7035=.0049 and two interior windows each narrower than
   p−2·.2821=.4263.
3. Two disjoint squares must separate on some face normal of one
   of them; the required center projection is at least 1 since both
   contain radius-½ disks. In the same outer window, if |Δy|≤1.28,
   every projection is at most .775(1.28+.005)<1. In the same
   inner window, if |Δy|≤.94, each projection is bounded by
   .94c+.427s (the larger coefficient gets the larger argument).
   This increases up to c=.775 on [1/√2,.775] because
   .94−.427c/√(1−c²)>0. Its upper limit is below
   .94·.775+.427·.633=.998791<1. These contradictions force the
   respective *strict* y spacings. The center span is <W−1.407=6.504,
   allowing at most six cheap units per outer and seven per inner window.

At most 26 can therefore be cheap. Any 28 cost strictly more than
26·.847426+2·.85=23.733076, exceeding the available 23.733.

## Replay

    sha256sum -c SHA256SUMS && python check.py | cmp - receipt.json
    python check.py ../../../s13_scalar_spans_only.csv | cmp - receipt.json

The second command optionally verifies the scalar-only source hash and
three cited entries. Exact rational arithmetic checks the strict bounds;
the general geometric reasoning is above. No target coordinates, solver
or scoring parser used.
