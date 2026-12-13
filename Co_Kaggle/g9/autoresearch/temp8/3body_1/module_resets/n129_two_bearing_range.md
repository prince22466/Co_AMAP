# n129 two-bearing chamber: width interval

This is an addendum to the exact 128 control in `n124_tips_and_n129_shoulder.js` (11.82842712, wider than the S13 n128 span 11.82509197), not a statement for arbitrary bearings or retained-core departures.

Let W=W0+delta (W0=9+2sqrt(2), 0<=delta<=.020). Keep both 4x4 cores at center offset ±(2.5,2.5) from square center, and the same inward triangle banks. Then chamber half-width A is unchanged and the two-bearing absolute y limits grow by epsilon=delta/sqrt(2)<.015. Use d=1/sqrt(2), b=4d−2, a=b/3, g=2d−2a and r=1+d−2a as in the original proof.

The mix of D and U cannot make five in the center band: the original lower separations exceed the relevant endpoint capacity by >.033, bigger than at most 2epsilon new span. Five on one side must all be U; replacing one of its four consecutive g gaps by the mixed gap raises it by >.085, bigger than 2epsilon. Six is impossible in any band.

If one side contains five, its sorted y_i are within epsilon of (i−3)g, consecutive x jumps >=2a−2epsilon, and alternating x_1,x_3,x_5 are within 2epsilon of the inner column, since the low endpoint is forced by the roof. A center candidate then has |dy|>=g−2epsilon from each of these three. Center area reduces to the two narrow strips about ±g, radius 3epsilon; at most two center pieces (0/45 bearings and exact native-axis separations), so total <=12.

If center contains five, all U, their span inequality yields sum(a−|x_i|) for i=2..4 <=epsilon and total loss from consecutive opposite signs <=2epsilon. Thus their internal signs alternate; y2,y4 are within epsilon of −g,+g. On their shared sign side, horizontal offsets to them are <=2a+epsilon for U and <=A−.5−a+epsilon for D. Exact SAT forces vertical distance >=g−epsilon to both. The side reduces to three y pockets about 0,±2g, each of width <=4epsilon: at most three. Other side ≤4 since a side five precludes a center five. Total <=12, as also when each band has at most four.

The upper width 11.848427… covers the material interval for an n129 direct gain ≥.002. Different orientations or a different common host are outside the claim. No earned score.
