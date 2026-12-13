# n183 → n184: a price for breaking the east train

**No 184 in the chart below.** Even after moving three east-body
roles non-rigidly and releasing the entire nine-seat horizontal row,
the best upper bound is 183. A common half-pitch has upper bound 182.
These are conditional upper bounds, not claims that either count was
attained in the changed chart. The real direct and half-pitch controls
each have 181. The verifier reads only owned S13 n183 and two local
body controls, never target or external poses.

## Host and simultaneous inventory

Normalize the n183 donor by setting its occupied bounding-box midpoint
to (7,7), using zero-based labels. Work in [0,14]², outward of the
13.9999 objective for this chart. Remove **all** of:

* Eleven original junction roles: 7–11, 111–114, 118, 141.
* Three newly displaced supports: 12, 115, 182.
* Nine upper-row roles: 119, 120, 98–104.

Three of the remaining 160 have the independent motion below. The
other 157 can each translate by ±.005 per coordinate and rotate by
±.005 radians. Require two actual paid upright seats with the same
independent tolerances at (2.5001564106918375, 4.6) and
(3.5001564106918375, 4.6). This leaves 162 paid positions, requiring
**22 more whole squares** anywhere, of any bearings. No paid role is
counted twice, and no free role has to stay in its old region. In
particular, #12 is *not* fixed to the seat recovered in the physical
half-pitch control. This proof does not assume the previous 5+2+5
doorway after the changes to the host.

Let t = −.3232640825322325 and f = (−sin t, cos t). For each role
i in the ordered train **181 → 176 → 177**, allow

    centerᵢ = Qᵢ + δᵢ f + εᵢ,   0 ≤ δᵢ ≤ 1.05,   |εᵢ|∞ ≤ .015,
    bearingᵢ = t ± .020 radians.

The only additional hypothesis is that both forward jumps
δ176−δ181 and δ177−δ176 are ≤.60. The δ values need not agree.

## Price of a new southern seat

Assign free centers to disjoint regions: y<4.6 (south), then x<4.9
(northwest) or x≥4.9 (east) for y≥4.6. Closed boxes covering the
corresponding boundaries are used for each upper bound. The shared
resource is the middle phase δ176. All 22 free positions would need
to fit with one common middle phase.

| δ176 band | South | Northwest | East | East center lower x | Overall upper |
|---|---:|---:|---:|---:|---:|
| [0,.15] | 6 | 6 | 9 | 4.90 | 183 |
| [.15,.30] | 6 | 6 | 9 | 4.90 | 183 |
| [.30,.45] | 6 | 6 | 9 | 5.56 | 183 |
| [.45,.60] | 7 | 6 | 8 | 5.99 | 183 |
| [.60,.75] | 7 | 6 | 8 | 6.30 | 183 |
| [.75,.90] | 7 | 6 | 8 | 6.35 | 183 |
| [.90,1.05] | 7 | 6 | 8 | 6.36 | 183 |

The first three lines preclude the seventh southern position.
The last four preclude the ninth east position. Thus the apparent
7 + 6 + 9 = 22 from independent best regions is not jointly payable.
With a common phase in [.30,.60], even allowing the independent
ε and angle perturbations, the respective upper counts are **6,6,8**
throughout (see both together_middle tests). A full 184 would have
to break the adjacent jump condition or another stated guard,
including the two-terminal placement.

### Coverage, including jump direction

Partition each δ into seven width-.15 bins. Use the higher bin at
internal endpoints and clip 1.05 to the final bin. For a common phase
in [.30,.60] both relevant bins can be taken closed. Bin center motion
plus ±.090 coordinate error is a superset since .075+.015=.090.

The original adjacent center differences agree with f to within
10⁻⁷ per coordinate. Two unit squares have center distance at least
one. For consecutive phases d then e the distance is at most
|1+e−d| + .042427 + .0000002; the second term bounds the difference
of the two independent ε vectors. Since e−d≥−1.05, a backwards
jump below −.043 is impossible. A forward jump ≤.60 spans at most
four bin indices. Therefore if the middle seat is in bin i, the first
seat is in bins [i−4,i+1] and the third in [i−1,i+4], clipped to
[0,6]. The replay retains **the full union** for each end, not just
a convenient phase. A free position need only survive against *one*
box of each compulsory role, and may even use a different end phase
from other free positions in this relaxation. This can only increase
the upper bound. The middle bin is shared by all three regions.

## Physical controls and the limit of the inference

| Control | Actual phases | South | Northwest | East | Count |
|---|---|---:|---:|---:|---:|
| Direct | 0,0,0 | 5 | 5 | 9 | 181 |
| Re-enter #12; move train | .5,.5,.5 | 6 | 5 | 8 | 181 |
| Diagnostic break; omit #119 | 0,0,.70 | 5 | 5 | 8 | 180 |

The first two use the matched sibling constructions for released
#115/#182. The half-step recovers one southern unit at the cost of
one eastern unit. This is measured, not inferred from the bounds.
The last control deliberately exceeds the jump guard by advancing
#177 alone and omitting #119 from the direct formation. It is legal:
there is **no** automatic contradiction for every larger jump. It
does not restore the four missing positions or suggest they will fit.

All three have side 13.999582779 or less under the four pinned v20
reader paths (decimal, Python float repr, pandas default and pandas
round-trip). All pairs and walls also pass the directed interval
test on the actual decimal geometry after translation by (−7,−7).
The maximum checked alignment error from the specified 162 reference
roles is below .00006 in each control. Exact paths, hashes, checks
and alignment errors are in receipt.json.

## Certificate and replay

The south and northwest tests cover all free centers with cells at
pitch .05 or .035, all bearings by 64 angular intervals of radius
<.012272 radians modulo π/2. For each pair, either unit's normal
basis may separate. At relative angle d, required separation is
(1+|cos d|+|sin d|)/2. Reduce the folded d toward zero by the sum of
the angular uncertainties before rounding the support down. If the
absolute projected half-plane bounds in a reference basis are a,b,
a rotation by ≤r can increase the maximum to no more than
max(a,b)+r min(a,b). Normal and reference rounding errors are below
one microunit each, checked with 10²⁴ interval arithmetic. Coordinate
differences are bounded by 14, hence normal rounding adds ≤28
microunits, center rounding ≤2 and integer truncation and the small
rotation allowance together <6 more. Use a conservative 48-microunit
support margin. Wall half-widths are reduced by .013. Skipped far
pairs are never rejected. Disk contractions use an integer-checked
lower bound on required separation, only when one ordering is already
impossible.

Each 8×8 group of adjacent cells has diameter <1, so at most one
seat is possible. Enumerate group sets, propagate possible cell masks
and bisect surviving masks with interval normal tests. A remaining
tuple, timeout or call-limit exit fails replay. The east row instead
uses an all-bearing .010 cell envelope. If its width and height are
X and Y<1, adjacent centers in sorted x must have horizontal spacing
at least √(1−Y²). Exactly test X² < k²(1−Y²) to cap the count at k.
For example at the first late bin [.45,.60] that rectangle is
[5.99,13.50] × [6.294721,6.52], so nine cannot fit.

From the repository's `Co_Kaggle/g9` directory:

    python -B -m autoresearch.temp8.dotty_1.astra63_bodybound184.replay /tmp/bodycheck184.json
    cmp /tmp/bodycheck184.json autoresearch/temp8/dotty_1/astra63_bodybound184/receipt.json

GCC/libstdc++17, Python with pandas, local pinned inputs. No stochastic
steps; one worker. Reference run: 6.42 CPU seconds including compiler
and children; peak process RSS 82,932 KiB.

