# Fixed n84 active-row envelope

Main board 1453a4277f46b07c95045126eb7a8643964d3b78. No input poses.
Compare n84 to scalar 9.697934799014925. Production W=9.676999.
Test exact nominal geometry, then guard by uniform center dilation
1+3e−8 and verify actual saved bytes on official v20 literal, round-trip
and pandas default. Require all sides ≤9.677 for a gain. At least 84
selected: retain first 84 in upright-label then row order. No follow-on
angles, phases, counts, runs or refit.

First validate analytical 83 (W production) and wider 84 (W=9+1/√2).
Their two corresponding shared-cost DPs must achieve at least those
counts. Count production calibration as one of the 120 charts.
Use the calibration charts first, then loop l, bearing, phase in the
order below, skipping the already-run production calibration.

- 81 upright candidates, i,j=1…9, centers i−½+δ[i>h(j)] and
  j−½+δ[j>h(i)] with δ=W−9 and h(x)=clip(x,l,9−l), l=1,2,3,4.
- d=1/√2. Row axes U=(c,s), V=(s,−c), relative to box center.
  Bearings (d,d), (21,20)/29, (55,48)/73, (4,3)/5, (15,8)/17,
  (12,5)/13. V=j+t, j=−7…7, t=0, ¼, ½, ¾, 3/2−(W−8)(c+s)/2.
- One contiguous tilted run per row, integer length 0…14. For each
  length test both closed wall endpoints, every open conflict interval
  endpoint in bounds, and a midpoint of each consecutive interval.
  Use exact Q(√2). For equal deletion masks retain longest, then least
  first-center U. Rows can all be empty.
- K is the prior deleted label set intersected with the union of all
  future reachable masks. Both arms use the identical transitions.
  Treatment: charge a deleted label once; comparator: charge it in
  every used row, tie on the true count. Deterministic first tie.
  Report physical counts (union of deletions) for both, not the
  comparator's surrogate.
- One thread, 90 process CPU seconds, no more than 10,000 states per
  layer, 2M paired transitions per chart, 50M overall, including DP
  control checks. Stop on cap or missing prerequisite. No upper claim
  from incomplete charts; completed scopes do not cover unrestricted
  placements. Replay winning masks independently by physical SAT.
