# n190 | Charge an off-angle receiver and its actual owners

**No score offer.** A cheap tile does not buy a cheap surrounding layout. One carrier at (4.6,4.6) and atan(1/3) costs just 7,547,272 in the previous marker test, but its nearest eight face markers require ≥2,662,537 more in vacancies or owner excess. One nearby slide mate does cover two of the missing obligations. A five-tile assembly really hits all five locally mandatory markers, yet its total debit is 2,567,057 too large even before charging any other vacancies.

From Co_Kaggle/g9 run `python -B -m autoresearch.temp8.dotty_1.astra63_off190.run` (~1.5 CPU seconds, one thread). No outside or submission geometry. The program verifies the existing all-center price witness from `astra63_skeleton190`, redoes the opening/compatibility arithmetic, and writes seven independently audited, unit-side controls. These are bounded research diagnostics, not a 190 assembly or a fit.

## Local ownership before fitting

Use the previous certificate's scaled point grid, with actual world positions given by the integer pairs in `markers` divided by ten. The two interleaved sets have even-even and odd-odd coordinates. Every upright, ±atan(3/4) or 45° unit at **any center** consumes at least P=10,000,003. Total weight is T=1,898,044,843. A common generic infinitesimal translation inside the open side-14 box avoids all incidental boundary ownership ties. Therefore one exceptional carrier of cost A leaves T−189P−A to pay **all unused marker weight plus all excesses above P**. We use exactly these incumbent weights; no repricing to favor this example.

Let Q be centered at (4.6,4.6) at atan(1/3). Its two normals are n=(3,1)/√10, f=(−1,3)/√10. A marker offset h in tenths is inside iff max(|3h_x+h_y|,|3h_y−h_x|)²<250. It hits 45 points and costs A=7,547,272. Slack is 497,004. Of 1,264 markers heavier than this, 8 already belong to Q and 1,256 remain mandatory. We focus on these eight nearest face markers, five of which are individually mandatory:

| Label | Coordinates | Value | Least nominal owner excess or vacancy |
|---|---|---:|---:|
| 0 | 5.0,5.0 | 1,023,925 | 1 |
| 1 | 5.2,4.4 | 893,322 | 893,322 |
| 2 | 4.2,5.0 | 547,203 | 203,195 |
| 3 | 4.8,5.2 | 216,436 | 216,436 |
| 4 | 4.2,4.2 | 465,668 | 465,668 |
| 5 | 4.0,4.8 | 118,194 | 47,262 |
| 6 | 5.0,4.2 | 547,203 | 203,195 |
| 7 | 4.4,4.0 | 633,458 | 633,458 |

For example, marker 1 cannot be discarded (893,322>497,004) or returned by a menu owner (minimum nominal excess 2,103,363). The mechanism is geometric, not just a rare-center histogram.

## Why the charges are forced

The eight points are rotations of offsets (.4,.4),(.6,−.2) about Q. The following guarded statements permit each Q independently ±.0005 per center coordinate and ±.010 radians, including a generic 18° comparator. For the generic translation allow .0006 total center error. All 45 carrier hits are unchanged: projected marker numerators are even, nominal interior offsets ≤14/(10√10), and nominal exterior has a coordinate ≥16/(10√10)>.50596, strictly outside the shifted carrier's maximum support .5(1+.010)+√2(.0006)<.50585. The interior margin also exceeds this movement.

1. In its associated **actual** face frame each selected point is outside its face by less than .011 and within .387 of the transverse midline: the nominal radial projection is 16/(10√10), the transverse magnitude at most 12/(10√10), and its nominal distance from Q at most √.4. Use |sin δ|≤.01, cos δ≤1 and the .0006 center guard.
2. Any separating direction for a unit owning the point must satisfy |v_t|/v_n ≤ .011/(.5−.387) < .098 in this frame, v_n>0. Otherwise that point still lies behind the support of Q. No face normal of any menu owner comes so close: the sine of the minimum angle is at least 1/√10−.010>.306. By the separating-axis theorem only Q's associated face can separate them.
3. Sign the owner's two axes toward the associated outward normal. Both normal projections exceed .306. The marker must lie deep enough to be inside but less than .011/.306<.039 along either axis from the corresponding owner corner. Thus all markers in the closed rectangle [0,.96]² beyond it in those axes are strictly owned. `incidence` tests this by integer dot products. At the nominal angle the depth bound along a diamond axis with integer normal dot ≥4 tightens to .006/(4/√20). This includes projection 14/(10√2) as well. The nominal argument retains slack for the infinitesimal translation.
4. Distinct markers on the same face are √.4 apart and cannot both lie in that same tiny corner. Points from another face have associated radial projection <.387 along the first normal and cannot lie on its separated side. Thus the eight owners, when present, are distinct. Charge for each either its unused weight or its owner's excess, not both. This gives 2,662,537 nominally and 2,437,135 in the broader guard. Even putting one such pivot at each of one to four distinct D4 corner copies (independent reflected hands) cannot reach 190 with the remaining tiles on menu: those neighborhoods are separated by much more than a unit diagonal and cannot share owners. The guarded excess over T is ≥1,893,343 in every case.

**Independent compatibility check.** Each required owner center lies within √2·.039 of its corner-extreme position. The script rounds those ideal centers to micro-units and retains only conflicts with strict penetration above .112, more than the combined center uncertainty including rounding. Its facet supports use integer dot products and under-rounded half extents. Of 5^8 assignments to four bearings or a hole, only 8,927 survive these generous conflicts, and none hits all five mandatory points. The key four-marker contradiction is shorter: pairs (0,1) and (6,7) each force an upright first owner and either positive-rational or diamond second owner. Either second owner at 1 necessarily clashes with the first at 6. This is a distinct support obstruction, not inferred from the cost table.

## A real two-exception rescue attempt

Add a same-bearing mate centered one normal plus any signed tangential shift t∈[−1,1] from nominal Q, on any of its four faces. Before charging the other contacts the second unit may spend at most P+497,004=10,497,007. For a face with primitive integer normal N and tangent F, a marker offset h in tenths belongs to the mate if 16≤h·N≤47 and |h·F−10√10 t|<5√10. Sort all events in units 10√10 t as integer ±5√10 with endpoints ±10√10. Integer-root sorting keys have <1 micro-unit rounding error and a checked minimum separation >100,000 micro-units. Event ties use either adjacent open ownership pattern after a common infinitesimal translation; normal thresholds have strict slack. The translated marker sets of Q stay fixed. For every cell, remove from the owner's bill **only** the points actually taken by the second unit. Charge its total weight and the earlier unavoidable costs for all other points.

| Face | Slide cells | Cheapest mate alone | Minimum with remaining local costs |
|---|---:|---:|---:|
| 0 | 63 | 9,403,402 | 12,065,938 |
| 1 | 63 | 9,622,433 | 12,068,534 |
| 2 | 63 | 8,352,774 | 10,968,049 |
| 3 | 63 | 9,015,936 | 11,045,015 |

All 252 cells fail, the best by 471,042. This continuum test is for the nominal matching angle, **not** arbitrary off-angle mates.

The constructive test chooses a face-3 sliding mate taking adjacent markers 6 and 7, with event-midpoint t=−.1264911064. Its own cost 10,218,298 passes the first limit, with 278,709 left. Real owners for markers 0,1,2 add excesses 1, 2,642,570 and 203,195. The resulting local overrun is 2,567,057. The same 18° comparator chooses t=−.1188056911; the same five marks clear and the same integer charge fails. Five marks are the one-pivot priorities, not a claim that no additional markers matter after admitting a second exception.

## Actual region return

The positive host is generated afresh: a 7×7 centered diamond lattice and 128 upright triangular bank seats (i,j≥0, i+j≤7, i≤6 on left or 5 on right, j≤6 below or 5 above). Nominal C=13.991994. For each of the eight receivers generate four possible owners at local inward depths .0025 and .0005, rotating the entire handoff convention with each face. Count every displaced host tile, not just the incoming markers. Test all 390,625 assignments, retaining only true pair-compatible owners (6,029 combinations). Equal-budget matched 18° uses the same candidates and host. No overlap-based numerical polishing.

| Arm | Costed operation | Final count | Hits among five |
|---|---|---:|---:|
| Coverage first, both angles | 177−17+7 | 167 | 4 |
| Count first, atan(1/3) | 177−7+3 | 173 | 2 |
| Count first, 18° | 177−8+3 | 172 | 1 |
| Paired local rescue, both angles | 177−16+5 | 166 | 5 |

The six representative assemblies and planted host all pass all-pair and wall checks, then a 1.0000002 expansion of centers only and a .000001 lower-left inset for positive transport margin. Four pinned v20 routes (decimal, Python, pandas default, pandas round-trip) measure side 13.991996598398798. Charges and exact face contacts refer to the unpadded construction. No free slot, no 189 precursor, no optimizer or upload. Other off-menu supports remain unresolved.

