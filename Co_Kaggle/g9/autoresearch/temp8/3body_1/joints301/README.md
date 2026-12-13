# Four wall joints at W=17.829: 297, not 301

**The maximum is 297 for the following split only.** Angles and centers
of the returns are free, but each whole returning square must lie in
one declared chamber. Other cuts, straddlers, or different held units
are not covered. No incumbent poses, optimizer, or score result.

In [0,W]² put the 11×11 grid rotated 45 degrees about the box center.
Put upright corner banks at inward grid offsets i,j≥0, i+j<9.
These four complete 45-cell banks would collide at all four wall
midpoints. Keep only offsets i,j≤6. The 39 retained per corner
plus 121 make 277. At each wall take x along the wall from its
midpoint and y inward. The chamber is

    |x| ≤ X=1.9145,    0 ≤ y ≤ Z+|x|,    Z=W/2−11/√2 < 1.137.

The side cuts are at distance 7 from either wall end. The roof
comes from the inner grid's exposed corner. On the bottom wall take
uprights at global lower left (7,0),(8,0),(W−8,0),(7,1),(W−8,1).
Rotate this set by quarter turns for the other three walls. The
checker verifies chamber membership, all walls and all pairs using
integer signs in Q(√2). Thus 277+4·5=297 fit simultaneously.

## Center bounds

Write d=1/√2. Reflect a center to x≥0. Its incircle imposes y≥.5
and distance at least .5 from the forbidden cone above the roof.
For x<d, y≥Z would give distance at most x/√2<.5. For x≥d the
entire tile lies on the right, since its circumradius is d. Writing
c≥s≥0 for its folded direction cosines, its half-supports on x and
y−x are (c+s)/2 and c. Thus

    y ≤ Z+x−c ≤ Z+X−(3c+s)/2 ≤ Z+X−√2 < 1.637,

since the concave sinusoid (3c+s)/2 is minimized at an endpoint of
[0,π/4]. All centers therefore have y span <1.137.

If x<.45 then y<.88. Otherwise Z−y<.257. If x+y<Z, distance to
the tip is <√2·.257; otherwise distance to the right ray is
(Z+x−y)/√2 < .707/√2. Both are below .5. Thus the whole central
window |x|<.45 holds at most one center: .9²+.38²<1.

## Two per outer side

Suppose two centers satisfy .45≤x₁≤x₂ and |y₂−y₁|≤.569. Take any
separating unit normal n with absolute components a,b. Let q and h
be the right tile's half-supports on x and n. The left tile contains
its incircle, so

    a(X−.45)+.569b ≥ a q + .5 + h.

For any bearing, a q + h ≥ .5 + a(a+b)/2. Indeed as the right tile
rotates this weighted sum of absolute sine/cosine supports is concave
between sign changes. Its minimum is at alignment with x or n. Those
values are a+b/2 and .5+a(a+b)/2, respectively; the latter is no
larger because their difference in reverse order is
(1−a)(1−a−b)/2≤0.

With D=X−.45=1.4645 the resulting inequality demands

    0 ≥ 1 + a(a+b)/2 − Da − .569b
      = .0355 − .069b + (1−a)(.9645−(a+b)/2)
      ≥ .0355 − .069b + .1285b² > 0.

Here a+b≤√2<1.415, 1−a≥b²/2 and the quadratic discriminant is
negative. Hence centers on either outer side are spaced by more than
.569 vertically. Three cannot fit in span <1.137. Total per chamber
is at most 2+1+2=5, attained above.

Replay with standard Python 3 and assertions enabled:

    sha256sum -c SHA256SUMS && python check.py | cmp - receipt.json
