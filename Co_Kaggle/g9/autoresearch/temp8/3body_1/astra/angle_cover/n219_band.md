# A continuous exclusion at 219 unit squares

Could 219 arbitrarily placed unit squares at one common angle fit in side 14.990? Not for the closed angle interval **4.924403459…° to 5.038778582…°**: the verified upper bound is **217**, independent of placement. This does not exclude other common bearings, mixed bearings, or n=219 itself. This is diagnostic information, not a better submission.

## Exact replay

    python certificate.py n219_band.json.gz

This standard-library checker uses rational and integer arithmetic only. Inspect the JSON inside gzip for the square side, interval, grid phase and integer-weighted cover. The endpoints are defined by tan(θ/2)=43/1000 and 11/250; decimal degrees above are display only. All centers and tile angles are unrestricted except for the common orientation. Tiles are closed unit squares and boundary contact is permitted.

1. For t=tan(θ/2) in [a,b], let m=(a+b)/2 and rotate the entire packing until its angle is 2 atan(m). The change in radians is at most b−a, since the derivative of 2 atan(t) is bounded by 2. A square container of side L rotating this far fits in a box of side L(1+b−a), since cos(d)+sin(d)≤1+d for the range used. In the new tile-aligned axes the allowed center region is a rotated square with half-side (L(1+b−a)−cos(2 atan m)−sin(2 atan m))/2. The sine and cosine here are rational.
2. Enumerate *all* grid cells of width 1/q that could intersect that center region. Halfspace tests are enlarged by the cell's exact projection (including touching cells). A q×q block of half-open grid cells has side 1, hence any two centers in it have both coordinate differences strictly below one and their aligned squares overlap. A nonoverlapping packing can place at most one center per block. Points on a grid boundary are assigned consistently to the adjacent half-open cell. Enumerating also closed intersections only overcounts possible cells.
3. For nonnegative integer weights on such blocks, take D = minimum total cover weight at any enumerated cell. Every feasible center receives at least D weight, but each block can pay for at most one center; thus count ≤ floor(sum(weights)/D). The solver only proposed the weights: the independent checker verifies this bound without a solver or trigonometric floating point.

**Controls.** controls.json contains poses, integer covers, and pinned-v20 decimal/round_trip/default results for two legal nine-tile cases: a 3×3 grid and a common-tilt staggered layout. Both certificates allow exactly nine, not fewer; both layout files certify across all three parser routes. controls.py regenerates the controls with g9-temp8's verifier on PYTHONPATH. At the midpoint, the exact single-axis slab checker enumerates all translation events and interval representatives; its best upper bound is 221, versus 217 from the two-dimensional cover on the whole band. Run `python slab_exact.py` to reproduce that comparison.
