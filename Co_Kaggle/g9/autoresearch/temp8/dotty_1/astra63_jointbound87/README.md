# n87: two banks compete for the same two positions

Run from the G9 directory: `python -B autoresearch/temp8/dotty_1/astra63_jointbound87/replay.py /tmp/check87.json`
then compare the output to `proof.json`. Requires the pinned sibling
`astra63_joint87` receipt and four controls, S13, v20 readers, pandas and a C++17
compiler. Single thread. No fitting or external poses.

## Host and actual controls

At material side 9.8338152699482707 the proposed shared key is a real upright
unit at (3.5,3.5), not a phase label. Zero-based S13 n86 positions receive
(+5.840267703748375,+4.640267703748374), then d = 9.833809 − 9.8205354074967484
on x,y for #28..61 and #73,75,77,79,81, on y only for #62..66,68,69, and on
x only for #67,83..85. Release #17,70,71,72,73,74,75,21,24,76,78,79,77.
The key abuts #16 and #20 to 1e-7, and its two substantial conflicts with
old #21,74 are paid. The host now has 73 old seats plus the key; 13 remain
to reach 87.

The four sibling controls (key 74, left 81, right 79, changed-phase joint
84) all pass raw all-pairs interval SAT, walls, registration to <1e-5 and
four v20 readers at width ≤9.833811650142700. Joining the independent left
7 and right 5 would only total 86 even ignoring clashes. Their nominal
placements give five strict cross-overlaps, all incident to L1 or L4
(indices in the respective independent nominal_seats arrays). Two disjoint
role pairs (L1,R2) and (L4,R4) start so close that if both identities in
each pair survive, at least one center in each must move **more than
0.42821 and 0.47918**, respectively. This follows by the triangle
inequality and center separation ≥1 for the inscribed disks, independent of
future bearings. The joint 84 uses changed phases, not the two held banks.

## Continuous capacity certificates, not solver status

Use the relaxed wall box [0,9.833820]². Held units may move independently by
±g on each coordinate and ±g radians around nominal. With held 74 and
g=0.0005, free centers **anywhere**, free angles within 0.001 radians
(mod π/2) of any of 0, ±original #5, ±original #21, π/4, the weighted cover
gives at most **12** entrants, hence **≤86**. This does not claim that 12 fit.
Any 87 in that host chart must leave the six tubes. The unconstrained-angle
search for a bound excluding 87 on the 74 host alone did not close.

With g=0.0025 on every held seat, all *free* angles arbitrary:

| Held in addition to the 74 | Counted free-center domain | Markers | Mass / minimum | Additional upper |
|:---|:---|---:|:---|---:|
| all seven left | whole | 3 | 6 / 2 | 3 |
| L1 and L4 only | x ≥ y | 3 | 6 / 2 | 3 |
| all five right | whole | 9 | 11 / 2 | 5 |
| R2 and R4 only | x ≤ y | 9 | 11 / 2 | 5 |

Thus each full independent bank forces a total **≤84**, even if every
other entrant is freely reassigned. The two-pin results cap only the
opposite half; e.g., preserving L1,L4 in a 13-entrant plan requires
at least ten on the strict left x<y. Preserving R2,R4 similarly requires
at least eight on x>y. Dropping either pin makes its particular marker
cover give zero guaranteed price (null upper); that does not prove a fit.
The half-domain rows are separate conditionals, never added.

## Why the certificate is safe

* `verifier.py` encloses sin/cos with integer interval arithmetic scaled
  by 10^24, alternating Taylor remainders and a Machin bracket for π/2.
  Each unit in a bearing interval α±d contains the concentric proxy at α
  of side q=1/(cos d+sin d). For arbitrary free angles use 64 contiguous
  intervals of half-width π/256, covering all angles modulo π/2. For
  the menu use the six specified intervals instead. Held proxies have d=g.
* `verify.cpp` uses microunit outer boxes starting from the full
  [0.5,W−0.5]². Disk clipping uses the maximum transverse separation
  and a downward-checked square root, contracting only forced orders.
  Wall pruning uses lower proxy supports. SAT on both axes of both
  proxies uses the lower extent qA/2 + qB(|cos δ|+|sin δ|)/2 on A's
  axes. A sector is pruned only if no separating face remains against a
  held unit, or wall/domain checks fail. A distant obstacle may be ignored.
  Closed splits cover both children. No pose sampling is used for rejection.
* Nominal normals and held centers are rounded with certified component
  error <1 microunit each. `maxp` uses the absolute midpoint projection
  plus both box half-width contributions, then floors. For SAT, the
  32-microunit slack exceeds 2×11 for normal error, 2 for center rounding
  and 1 for flooring. Disk boxes add 2 to each held radius. Marker hits
  use a strict upper projection test on both free axes, with threshold
  half of floor(q×10^6)−32. Each coordinate difference is <7.5 here
  (markers between 2.101 and 7.5, free center in [0.5,9.333820]);
  16 microunits suffice for normal and floor error. Thus every awarded
  marker is in the **strict interior** for the entire surviving cell.
* One marker cannot belong to interiors of two non-overlapping squares.
  If every surviving leaf-angle box pays ≥m>0 in integer marker weights
  and the total mass is T, at most floor(T/m) free units fit. For the
  six tubes, 220,679 leaf-angle boxes certify T=12,166,667,952 and
  m=965,289,516 (140 markers). For the left and right conditional charts
  154,925 and 330,635 leaf-angle boxes respectively suffice. The sparse
  witnesses in `markers.json` were discovered via numerical pricing on
  a 72×72 lattice of pitch .062, then rounded; replay proves the bound
  directly and does not rely on how those weights were chosen.

All results are chart-specific; no unrestricted n87 theorem, narrower
n87, score improvement or upload.
