# A two-ended replacement reaches 130, not 131

**Synthetic result at W = 11.9143.** A legal 130 is verified separately
from a sharp cap on changing ten seats. After releasing five at each
end, the remaining 120 allow at most ten **in the two stated boxes**.
Both boxes can be used simultaneously, and the conclusion holds for
the entire stated shared slide. Arbitrary bearings are allowed for the
replacements, even when they cross the extension of a panel face.
This does not cover further releases, wider boxes, a bent panel, or
arbitrary 131 layouts. No optimizer, target coordinates, parser result,
submission or score improvement.

## The control and the exchange

In [0,W]² put q=x+y, p=y−x and d=1/√2. In a corner, Tk denotes the
upright units [i−1,i] × [j−1,j] in inward wall coordinates, i,j≥1,
i+j≤k+1. Use T10 at SE (55), T9 at NW (45), and T1 at SW and NE (2).
Put a 14×2 grid of 45° unit squares centered at q=W+z, p=.5. The
centers in world coordinates are

    x = W/2 − .25 + z/2 + (i−j−6)d
    y = W/2 + .25 + z/2 + (i+j−7)d,     i=0…13, j=0,1.

The only shared motion allowed is |z|≤W−2−14d, i.e. longitudinal
slide up to the ordinary cap supports. At z=0, of 8,385 unordered
pairs 373 touch and 8,012 strictly separate. All 520 wall inequalities
pass. The exact checker verifies the two limiting controls as well,
and a common SAT separating axis at both limits for **every** pair.
All projected gaps on that axis and all wall gaps are affine in z,
which proves legality throughout. The arithmetic uses exact numbers
(a+b/√2)/20000; subtraction and integer squaring determine signs.

At SW release T1, both grid cells with i=0, SE cell (10,1) and NW
cell (1,9). At NE release the images under (x,y)→(W−y,W−x) at z=0
(the last grid column moves with the slide). This leaves 120. Seek
eleven new units, each entirely in one of

    B = [0,W−9] × [0,W−8] = [0,2.9143] × [0,3.9143]
    or its image under the same reflection.

The boxes are disjoint. They need not be filled by the original shapes
or with a prescribed split. Restoring either side alone gives 125;
restoring both gives 130. The checker verifies the 120, both 125s and
the 130 at each endpoint and at zero, including membership in the local
boxes of all restored units. At either endpoint the 130 has 374 touches
and 8,011 strict pair gaps. Contact is allowed.

## A single inner obstacle suffices for both ends

The retained 12×2 grid is a **solid** rectangle. Its exact extents are
q=W+z±12d and p=.5±2d. Its near q-face is at most 2W−2−26d < 3.444
and its far face is above 20. It contains

    P = { 3.444 ≤ q ≤ 20, −.914 ≤ p ≤ 1.914 }

for every z. The reflection replaces q by 2W−q and z by −z, preserving p,
so in reflected coordinates the same P works. We may ignore all other
obstacles for the upper bound. In particular P is a **finite rectangle**,
not the half-plane q≥3.444. Its near edge runs from L=(.765,2.679) to
R=(2.179,1.265).

For a unit in B let (x,y) now denote its **center**. Its incircle
requires .5≤x≤2.4143, .5≤y≤3.4143, and distance at least .5 from P.

* If p>1.914 and q<3.444, then .5≤x≤.765, 2.414≤y≤2.944,
  so distance to L is at most .265√2<.5. If p>1.914 and q≥3.444,
  then q<20 and p≥1.914+d. Hence x<.794 and y>3.121.
  This is the single high pocket.
* If p<−.914, then y<x−.914≤1.5003. For x≥2 we have
  |x−2.179|<.236. Distance to R forces |y−1.265|>.425, so y<.840.
  This includes straddlers to the right of the face.
* If −.914≤p≤1.914, distance to P gives q≤3.444−d<2.737.
  We next sharpen the **y** bound in this middle band.

### True-square support in the middle band

We claim y≤3.444−√2<2.030. Suppose instead y>3.444−√2. By SAT
there is a separating unit normal n=(a,b) pointing from the unit toward
P. The point on P with the same p at q=3.444 shows a+b>0. A P-axis
separator can only use (1,1)/√2. Write c≥s≥0 for the magnitudes of
the folded unit axes. On that separator q+c≤3.444 and the left wall
requires x≥(c+s)/2. Since 3c+s≥2√2 (the concave sinusoid has its
minimum at an endpoint on [0,π/4]), this proves the claim in this case.

Otherwise n is an axis of the new square. Then x≥(|a|+|b|)/2 and
n·(Z−(x,y))≥.5 for each of L and R, with Z the respective endpoint.
If b≤0 the L test fails since y<2.237, x≥.5, and .265<.5.
If a≤0 the R test fails since x<.708 and y>2.029.
It remains to consider a,b>0.

* a≥b: put t=b/a. The L test and x bound imply
  y≤L_y + (L_x−F(t))/t, F(t)=(2+t+t²)/(2√(1+t²)).
  Here F(1)=√2 and F′(t)=(1+t³)/(2(1+t²)^(3/2))≤1/2.
  Thus F(t)≥(1−t)L_x+t√2 since L_x=.765<√2−.5.
* b≥a: put t=a/b. The R test implies
  y≤R_y+t R_x−G(t), G(t)=(1+t+2t²)/(2√(1+t²)).
  Replacing the denominator with 2√2 gives
  √2−G(t)≤(1−t)(2t+3)/(2√2)≤(1−t)R_x.

Both imply y≤3.444−√2, as required. This argument uses the axes of
the incoming unit as well as both panel axes; it does not require the
unit to lie wholly below the extended line q=3.444.

## Five diameter parts

In u=x−.5, v=y−.5 the high pocket is contained in [0,.294] ×
[2.621,2.915]. For all remaining centers the cases above give v≥0
and the following upper bounds:

| u interval | v ceiling |
|---|---:|
| [0,.995] | min(1.530, 1.737−u) |
| [.995,1.15] | .750 |
| [1.15,1.60] | .600 |
| [1.60,1.915] | .340 |

For example, the right straddlers have v<u−.914 when u<1.50 and
v<.340 otherwise. In the middle band v≤1.737−u, so each ceiling
follows. The checker lists four explicit rectangle unions covering the
low set (origin, east, north, center). It checks every closed vertical
slab between consecutive rectangle edges using the larger, left-hand
ceiling for that slab, not sampled centers. Shared boundaries may be
assigned to either covering part. The squared diameter bounds for the
four unions are .980000, .962000, .983309 and .970625; the high part
has .172872. They use all pairs of rectangle extremes including
different rectangles of one part. Each is <1, so at most one unit
incircle center is possible per part. Hence at most five per end,
simultaneously for all z, and 120+5+5=130 is sharp for this chart.

## Scalar comparison and replay

S13 binary64 scalar context only: 130 already fits in 11.902430645982058,
so this 130 is **worse**, by .0010410112 score units. A *hypothetical*
131 here would save .0030893816 against 11.949659588035882, or
.0036374170 if an ordinary frame also improved 154. Neither was
constructed; no descendant or score is claimed.

Standard Python 3, assertions enabled, from this directory:

    sha256sum -c SHA256SUMS
    python check.py | cmp - receipt.json

Optionally add the pinned scalar table as the only argument to verify
its SHA and those three references:

    python check.py ../../../s13_scalar_spans_only.csv | cmp - receipt.json
