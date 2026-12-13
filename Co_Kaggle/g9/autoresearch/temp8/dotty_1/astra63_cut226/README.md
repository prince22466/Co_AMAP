# n227 → 226: cut a double crossing and reconstruct both exits

**Scoped negative.** One deleted brace can pay for *both* adjacent transverse crossings. A split in longitudinal phase changes a third crossing from a tilted support to two different wall-parallel faces. These are real changes, not enough seats. The best ordered registration with this cut carries 219 at the target, versus 220 deleting an ordinary mobile role. No whole-box fit, offer or submission. No n226 or external poses used.

From Co_Kaggle/g9 run `python -B -m autoresearch.temp8.dotty_1.astra63_cut226.run`. Receipt `43d4bb9766c39a31ae01a3f38274287a0c5e14b0458f4e6952d724a8c626dcdc`; example 3.04 process CPU s, peak 113092 KiB. One process, single-thread math, deterministic, no random choices. Inputs: S13 and v20 notebook, both pinned in receipt, with local helpers ultra_318.strike and ultra_58_phasehub.core.

## A paid two-tooth cut

IDs are zero-based in the owned n227, normalized to the positive quadrant. Its width is L=15.563625652325179. Goal W=15.530533905932752 versus S13 n226 scalar 15.535533905932752. Work box C=W−.000007. Mount the original 173 axis roles by preserving the integer distance from their respective walls. E.g. upper-left moves by (0,C−L), lower-right by (C−L,0).

Why #211? Its vertical load is #201→211→212→222→111→104→96 at the top. Its horizontal load is #202→211→220→219→123→122→121 at the left. Dropping it and only moving one of those end posts to the vacancy would leave the other path paid in the old geometry. Instead use the new three-cell L to change **both** exit directions.

Let t = −θ167 = .59125066919, e=(c,−s), f=(s,c), c=cos t, s=sin t, h=(c+s)/2. Relative to (5,C−7), replace the two upright centers (.5,.5), (1.5,1.5) by

    A = #201 = (h,v), B = #202 = (2−v,2−h)
    v = 2−h−1/(c+s), angle(A)=angle(B)=−t.

A exactly clears #210 in x, B clears #213 in y. Since B−A=(1,1)/(c+s) their f separation equals 1. They fit together, including all untouched neighbors. At width L this substitution alone gives a legal 226 with the unmodified original grain. Its guarded export spans 15.56362856505: a positive mechanical control, **not** a score gain.

## Reconstruct the inner grain and charge every blocker

For all 54 old nonaxial slots take nominal bearing −t, including the six different terminal bearings. Fix the e-coordinate U to the value for the donor center translated by (C−L)c·e. This keeps the old transverse contact distances to the southeast bank. Longitudinal V is initially the donor projection along f. Search continuous V, retaining its original order only for pairs less than a pitch apart in U. Try both a local registration |ΔV|≤1/(c+s)=.720645916 and unbounded travel (32 exceeds any in-box displacement). This is not a search over arbitrary directions or transverse coordinates.

At target, the new teeth clear #191 and #192 along e by .03464869 and .11086889. All of #191/181/171 and #192/182/172 return in the cut. For a third crossing, set the three NW-edge slots #191–193 back by .05767036 along f; set #204 forward by .04157654. This puts #193 exactly one h+.5 below #203 and #204 exactly one h+.5 to its right. The original e separator fails on each by .04592928. The other lanes must not move by the same amounts: that would collide #173 with #163. The event reconstruction places the other members independently. All twelve grain roles of these four ranks (#191…#204 rows in A[7:11]) are present in both cut witnesses. The contact block in receipt gives nominal SAT and x/y/e/f projection differences for eight links; only actual square normals count in SAT.

Both controls use the same host and return budget modulo the indicated change. Erase deletes #211 with upright exits unchanged. Rattle deletes #57 instead, leaves #71 alone and makes no transfers to either rattler. Each case must return 54 labels in addition to 172 retained. The table shows actual paid counts, not upper estimates.

| Deletion and reconstruction | At L, original tilt grain | Local travel | Unbounded travel |
|---|---:|---:|---:|
| #211 + two teeth | 226 | 219 | 219 |
| #211 only | 226 | 218 | 219 |
| #57 only | 226 | 218 | 220 |

The local gain reverses with long slides. The local scope is a diagnostic chosen after inspecting travel budgets, not a held-out result. For the unbounded cut, #30,35,65,71,72,189,196 are unpaid; its largest realized slide is 1.142406. The upper proof below explains why no alternative choice of unpaid labels beats the table under the specified constraints.

## Reusable ordered-slot method

At fixed U an unknown square is confined by four wall inequalities to a V interval. Subtract the open forbidden interval of each retained post. Relative to a post in (U,V) coordinates, write d for U difference, z for V difference. An upright obstructs if all four inequalities hold:

    |d|<g, |z|<g, |cd+sz|<g, |−sd+cz|<g,   g=.5+h.

For a matching tooth only the first two, with g=1, apply. Between two returns separated by less than 1 in U, their ordered V difference must be at least one. All other pairs need no scheduling edge. Thus, for any subset of the 54 labels, process its members in donor V order and put each at the earliest available point above all predecessor bounds. By induction later choices can only tighten those bounds, never rescue an earlier failure.

A failed placement identifies a predecessor chain. Retest and shorten the chain; at least one of its members must be omitted. Solve the growing minimum hitting set on these constraints by branching over each member of a shortest remaining chain with memoization. Test the surviving labels again. Stop when the returned positions really coexist, or fail the run at the iteration limit. No limit was reached. The final cut snaps the four slots specified above to their switched contacts, still obeying the schedule. The all-pair audit is independent of the order test. The complete loop takes 219–744 distinct trial calls per case, learning 22–63 chains.

## Guarded upper verification

A separate integer pass rechecks each learned chain in a *relaxation*. The actual chart fixes the 172 host roles for each arm and the 54 registered slot addresses, with one selectable unit per slot. Each held center can deviate independently by ±δ in each Cartesian coordinate, each return by ±δ in U, and all bearings by ±δ radians, around their nominal mounted/reconstructed values. Allow δ extra longitudinal travel in the local case. Keep V order only on the necessary close-U pairs. No assertion is made for different slot populations, unrestricted transverse exchange, or independent removal of further held roles.

A held square differs from its reference by Hausdorff distance ≤(√2+1/√2)δ and a return at the same V by ≤(1+1/√2)δ. Two such errors sum to less than 5δ. Therefore if every SAT direction of the nominal pair overlaps by more than this, their center difference is strictly inside the Minkowski obstacle by more than the maximum support change. Independent spins cannot evade it. Discount all supports by 5δ+2·10⁻⁷; relax walls through W. Drop the precedence edge entirely if the transverse separation could suffice, otherwise require only 1 minus this discount in V.

Use integer units 10⁻⁹. Reference sine, cosine, projections and half-widths are rounded from the declared binary64 references with <10⁻⁹ error each. The 200-unit allowance covers their effect: each tested projected coordinate has magnitude <24, projection differences <48, and the sum of errors in two products, translations, supports, and endpoint rounding is below 150 units. Retain the full open complement of each inward-rounded obstruction; wall lower bounds round down and upper bounds up. The integer earliest-availability test does not restrict centers to a grid: integral endpoints and integral difference bounds imply that the smallest feasible real successor also lies on these endpoints or shifted predecessor values. Compute the minimum hitting number again using only chains that still fail in this relaxed chart.

At δ=.00005 the caps match every corresponding lower witness above. At δ=.0005 they relax to local 220/219/219 and unbounded 221/220/220 in table order; these looser numbers are upper bounds only. This excludes 226 in these registrations, not in general.

## Mechanical audit

The ten CSVs include the original source, three wider controls, and six material-box partials. Export via 1.0000002·center+10⁻⁶ in each coordinate without scaling any square. Verify each nominal geometry, all unit-pair SAT and wall margins after padding, and the pinned v20 decimal, Python, pandas default and pandas round-trip parses. All six target partials span 15.53052981203813. Receipt lists file hashes and check results. Partial CSV row order is host then paid. Wider controls use surviving original axial IDs followed by original nonaxis IDs. Only the source uses unmodified order.


The separate portable replay reproduced all ten CSVs and the receipt byte for byte in 2.71 CPU seconds / 112,960 KiB peak RSS. The [companion capacity check](../astra63_cutbound226/README.md) tests arbitrary returns in a different guarded chart.
