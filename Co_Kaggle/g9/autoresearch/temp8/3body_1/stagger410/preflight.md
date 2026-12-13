# n410: two missing wall clearances cannot be bought by 18 column slides

Set d=1/√2, u=d(x+y−W), v=d(y−x) in [0,W]². Take grid corner
banks T(r) with nonnegative integer inward offsets i+j<r. SW and NE
get T(7), SE and NW T(12). At W₀=13+11d fill [−9,9]×[−5.5,5.5]
in u,v edge to edge. Adjacent banks need 7+12≤W₀, opposing
clearances are 8+18d≤W₀ and 13+11d=W₀, the plate needs 29d≤W₀.
Thus 56+156+198=410 true units; W₀ is wider than S13's 20.7627125925.
A hypothetical W=20.740 would save .00112169 directly.

At W=20.740 keep just these banks. Allow 18 intact 1×11 bars with
arbitrary translations and a common yaw |β|≤10° from the v direction.
Below c=cos β and s=sin β. Orthogonal coordinates
are a=cu+sv, b=−su+cv. The free v extent is |v|≤B+d with B=(W−13)d:
the T(12) tips are at ±B, u=(2j+1)d, j=−6,…,5; their intervening
edges rise at most d, and farther out the wall |u|+|v|≤Wd takes over
by |u|=12d. Also v=0 meets opposing T(7) tips at u=±L/2, L=2(W−8)d.

Every longitudinal fiber of every bar has v length 11c>B+d and
therefore contains v=0 in its interior along the fiber. Its a interval
across the bar has width one. The 18 such intervals at v=0 have
disjoint interiors and lie in [−cL/2,cL/2]. Since L<18.018 this
gives c> .999 and |s|<.045; the tighter bound |s|<.04354 follows
from L²=2·12.74² and c≥18/L. All gaps, including boundary margins,
have total length <.018. Closed zero-length gaps count.

For each of three consecutive u tips (−d,d,3d), the interval
[cu−B|s|,cu+B|s|] must contain a gap point. Otherwise both ends
project strictly inside the same bar. At either projected a the fiber
contains v=0, so its upper b endpoint must not exceed the upper tip b,
and its lower endpoint cannot be below the lower tip b, respectively.
A tip interior to a bar would overlap a bank. Thus 11≤2Bc, impossible.

Since 2B|s|<.477, consecutive selected gap points are >.935 and
<1.892 apart. Their gap indices must differ by one: zero gives <.018,
two or more gives ≥2. But first to last exceed 4dc−.477>2.348, not
≤2.018. Bounds use .707106<d<.707107. This rejects only the stated
intact common-yaw bar class, not split columns or different angles.
No fit or incumbent poses.
