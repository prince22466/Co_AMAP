# n229: inter-band transfer opens, but at least four roles must change

**No score offer.** Only pinned n229 poses were used. At the requested material gate 15.644818082210202, at most **225 of the original 229 roles** can be retained inside the motion/bearing chart below. This is a necessary change count, not a packing result for 225, a global upper on the number of squares, or an exclusion at every width up to S13. The wall supports of the two bands do overlap, yet either band on its own has a material obstruction even after all inter-band contacts are removed.

## 1. Survey and directional stress

The input has 137 angles literally zero and 29 other angles within 0.073° of upright, 45 near 26° clockwise (A), and 18 near 28° clockwise (B). The exact-decimal geometry has side 15.649818082210202 to displayed precision. Of 26,106 pairs the smallest numerical SAT gap is 1.38×10⁻¹⁴. Within 10⁻⁷ of active there are 12 left, 12 right, 11 bottom and 9 top wall supporters, with three A/B contacts: #157–161, #158–162 and #159–160. The receipt contains their zero-based source IDs.

stress.py tests an assigned-normal model first. At the **exact source bearings**, retaining the selected signed separating faces gives these conservative, rounded-down lower bounds:

| Weighted proof | Rows | Width ≥ |
|---|---:|---:|
| Mixed pressure through #159–160 (normalized load 0.123047) | 79 | 15.649818082205 |
| A with all B roles and constraints absent | 81 | 15.649149502196 |
| B with all A roles and constraints absent | 34 | 15.649818082208 |

This is a nonunique pressure network: one valid near-tight route crosses the seam, but such a crossing is **not required** for a near-tight lower bound. Only the marked rows of each proof need to hold. The angle/face restrictions are important. LP duals suggest nonnegative weights. For each row a·p + bL ≥ h, rounding down h by 10⁻¹⁸ covers all 10⁻²² coefficient errors for L≤16. The replay sums integer weighted rows and uses 0≤pᵢ≤L to pay every remaining coefficient, i.e. L ≥ Σλh / (Σλb + Σ positive parts of Σλa). No optimizer status is used as proof. The mixed proposal deliberately asks for weight ≥0.1 on #159–160 to check whether a near-tight coupled route exists.

## 2. Concrete interface change

In the detached six-role block #157 through #162, assign #157–159 the bearing of #160 and #160–162 the bearing of #157. Add x displacements (+.010,+.009,+.009,−.008,−.009,−.010), no y displacement. All 15 internal pairs are legal, minimum gap 0.00051429967. The smallest of the nine cross-family gaps becomes 0.0088272682. This opens all three previously active cross-family contacts simultaneously. It is not a full witness. Reintroducing the other unchanged squares at their original coordinates gives nine definite overlaps, led by #157/#156 at approximately −0.0225983. The next proof explains why allowing other local motion is not enough on its stated chart. There is no 229 candidate to score.

## 3. Seven obstructions with all faces free

The proof rounds the chart side *up* to 15.644818083. Subtract the source physical lower-left corner from all reference centers. All distances and role limits are in this fixed frame. A narrower square fits in this chart after translation if its centers meet the bounds there.

**Upright rails.** Keep each participating near-upright center within ±0.20 per coordinate and its folded angle magnitude ≤ its source magnitude + 0.000018 radians. This permits e.g. snapping every one to exactly upright. An inner axis-aligned square of side 1−|source angle|−0.000018 then lies inside each. The recorded ordered rails check transverse overlap and correct longitudinal order even after the moves. Consecutive inner squares therefore advance by at least the sum of their half-sides. Starting at a wall, the resulting one-sided position bound and the opposite displacement bound guarantee that the computed virtual corner lies in the relevant post, even if it is not the actual corner.

**A-band chords.** These six segments run from a guaranteed point of the left upright to one of the right upright. Each must cross all four indicated units. For perfect upright rails the common length would be √((W−12)²+(W−14)²)=3.99876548. Using the actual conservative rail lengths instead gives:

| Posts | Interior roles | Segment length | Euclidean movement per interior center | Bearing allowance |
|---|---|---:|---:|---|
| 9 → 65 | 134 133 132 131 | 3.999301 | .080 | ±.16 rad |
| 100 → 74 | 138 137 136 135 | 3.999386 | .100 | arbitrary |
| 106 → 82 | 142 141 140 139 | 3.999205 | .025 | ±.076 rad |
| 112 → 89 | 150 149 148 147 | 3.999248 | .080 | ±.16 rad |
| 118 → 95 | 154 153 152 151 | 3.999185 | .100 | arbitrary |
| 124 → 101 | 158 157 156 155 | 3.999066 | .015 | ±.076 rad |

Here the bearing differences are measured **from the segment**, clockwise inclination 24.290°–24.295°, modulo 90°. The checked limits contain the source bearings as well as the switched angles for #157 and #158.

Let c=cos δ, s=sin δ for folded difference δ∈[0,π/4] from the line. An offset h from the center gives chord length ≥1 whenever |h|≤(c+s)/2−cs. This follows by slicing a unit square: the middle region has length 1/c; outside it the tail length is ((c+s)/2−|h|)/(cs) (axis case by continuity). For arbitrary bearing the threshold is ≥(√2−1)/2>0.2071. For δ≤a it is ≥(1−a−a²/2)/2. The replay checks every offset plus the allowed center radius is strictly below this sufficient threshold and the orthogonal projection remains strictly between posts. The projection is inside the inscribed disk. Neither chord can extend past a segment endpoint without putting that post's material point inside the tilted square. Thus the four chords would require length ≥4 on a segment strictly shorter than 4. No specified contact faces or other tilted squares enter this argument.

**B-band elbow.** Six roles #170,169,168,167,174,171 may move independently by radius .14 and take any clockwise angle within .002 rad of θ=2 atan(.246827)≈27.730021°. Both major inherited B bearings occur in this range. Put E=(c,−s), N=(s,c). The signed-axis screen checks all pairs along two paths, including both owners of each normal:

    post 197 → 170 → 169 → 168 → 167  (E)
    post 195 → 174 → 171 → 167        (N)
    167 → post 113                    (E or horizontal)

It compares the maximum projection possible over center boxes, plus the full normal uncertainty, against the minimum pair support. Only the displayed normal families survive. For a surviving tilted face use h=1 internally or 1/2 measured from the virtual point of an end post. If R is the sum of allowed center radii and d the nominal edge vector with the virtual post used, positive forward projection and a turn ≤.002 give the linear lower bound h−.002(|d·transverse|+R) on the reference-axis projection. The two paths bound E·p₁₆₇ and N·p₁₆₇ separately. A final E separator exceeds the budget to post 113 by 0.003734212. If horizontal instead, use x₁₆₇=c(E·p₁₆₇)+s(N·p₁₆₇) and a half-width ≥(c+s)/2−.002. This still exceeds the available x by 0.000457879. Values here are geometric projection deficits, not score changes.

**Counting distinct changes.** These seven proofs involve 158 distinct roles. Exactly 42 of the upright roles appear in two proofs; every pair of proofs has exactly two such crossings. No role appears in three. The other 116 participating roles occur just once; the 71 remaining source roles are not needed at all. Any configuration at the gate must invalidate every proof. Even if one displaced or reassigned role neutralizes both proofs that depend on it, at least ceil(7/2)=4 roles must leave the specified charts. This does not claim that any four exceptions suffice. The directional-stress restrictions of §1 do not apply to this count.

## Replay

From the G9 directory containing submission_13.csv and autoresearch, with assertions enabled:

    D=autoresearch/temp8/dotty_1/astra63_load229
    python -B "$D/load.py" "$D/trial"
    python -B "$D/stress.py" "$D/trial"

Both replays need only Python's standard library. The source survey and isolated transfer use rational Taylor polynomials through degree 24, evaluated on input angles of magnitude below 1/2 rad. The omitted error is <10⁻³⁰, then normals and centers are rounded at 10⁻²². The gap signs tested use >10⁻¹⁹ clearance and chart radii include an extra 10⁻⁹. All proof decisions use integers or fractions; floating values are for display. To regenerate in a fresh directory, substitute a new path and append --write to both commands. Only generating the pressure weights needs NumPy/SciPy, with one solver thread and single-thread BLAS. The pinned coordinates, board and repository submissions were not modified.

