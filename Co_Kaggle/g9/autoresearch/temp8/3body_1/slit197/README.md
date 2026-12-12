# n197: the proposed wall slit has the wrong phase

Let d=1/√2, W₀=11+5d. The central box [3,W₀−3]² holds 25 tilted
units (a centered 5×5 block at 45°) and four upright corner stairs of
lengths 4,3,2,1. The inner corner sums of the stairs are 5 in
box-local coordinates, tangent to the central block. The six outer
columns supply 14 uprights each; six strips between the columns add
8 each. Total 65+84+48=197. The checker uses doubled coordinates
a+b/√2, testing every wall and all 19,306 pairs along x,y,x+y,x−y.
This ties the pinned scalar 14.535533905932752 to roundoff.

The proposed exchange at W=14.527 turns [3,4]×[6,7] into a diamond
centered at (3−r+d,6+t+d) protruding into [2,3] by r, 0<r<d.
At t=0,r=.20 its max x+y decreases by r−(3d−2)≈.07868, but this
ignores the wall-column occupants. Keep the adjacent vertical
supports y=6 and y=W−7, so 0≤t≤1.527−2d. The left tip's height
6+d+t is strictly above 6.527 and below 7. A positive-width sliver
of the diamond occupies the column at that height.

Fourteen upright unit squares contained in that width-one column
must span its full width horizontally. For any gap with j seats
below and 14−j seats above, the entire gap lies in [j,j+.527].
No such gap contains the tip. Indeed the example t=0,r=.20 uses
the open vertical interval (6+d−r,6+d+r) in the column, leaving
at most six seats below and seven above. No width improvement is
demonstrated. This is not a bound for changed bearings, staggered
columns, moved neighbors or other n197 packings.

Replay: `sha256sum -c SHA256SUMS && python check.py | cmp - receipt.json`.
