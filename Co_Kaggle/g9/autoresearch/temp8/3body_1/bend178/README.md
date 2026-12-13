# The mirrored two-bearing launch cannot reach 178

At W=13.838 set h=.838, a=2+h, b=1+h. Fix the NW T11 and SE
T12 upright banks (inward integer cells i,j≥0, i+j<rank). Fix two
SW upright caps filling [0,1]×[0,2] and their NE images under
(x,y)↦(W−y,W−x). These are 148 units.

In the SW half x+y≤W the launches have axes u=(c,s), n=(s,−c),
(c,s)=(45,28)/53. The NE half uses their reflected bearing. The
bend is at the diagonal through the NW tip (6,7.838). Each half
can contain at most 14 launches, not 15. This includes reflected
pairs launched from the SW half: a tile crossing the mirror has an
interior point on it shared with its image. The oblique bearing
is not itself mirror invariant. This is a **176 upper bound**, not
a 176 witness and not a result on other angles, cross-seam
interleavings or unrestricted 178. No solver or incumbent poses.

## Length

Use (u,n) coordinates [t,t+1]×[v,v+1]. Put P=c+s, r=c−s. The
minimum world x,y are X=ct+sv and Y=st−c(v+1), giving t=c(X+s)+sY.
Avoiding the SW caps requires X≥1, Y≥2 or t≥c+2s: extend them
outside the host to the southwest quadrant, then use its facing
separating normals x,y,u. If Y≥2, the left vertex (X,Y+c) has
Y+c>a so the NW bank forces X≥1. When X≥1, the right vertex has
X+P>b; avoiding the SE quadrant x≥b,y≤1 therefore needs Y≥1 or
v+1≤sb−c. Thus

    t≥min(c+2s, c(1+s)+s, A)=A=(1−s(sb−c−1))/c.

Here are the continuous stair bounds (the same elementary projection
used in the earlier doublet107 proof, now with different width and
a mirror cut). The extrema of x−y occur at (t,v) and (t+1,v+1).
The banks give y≤a+floor(x), x≤b+floor(y).
At the first vertex let z=frac(x). The forward u edge gives y+s
≤a+floor(x) if z+c≤1, by the left limit; otherwise
y+(1−z)s/c≤a+floor(x). Both force y−x≤a−s. At the second vertex
put z=frac(y). If z≥s, x−y≤b−s directly. If z<s the backward u
edge crosses the lower step (its full length fits inside the walls);
the lower limit gives x−zc/s≤b+floor(y)−1, hence
x−y≤b−1+c−s<b−s. Consequently

    −a+s ≤ rt+Pv ≤ b−s−2c.

The corner (t+1,v) obeys P(t+1)−rv≤W. The second vertex gives
r(t+1)+P(v+1)≤b−s. Multiplying by P and r, then adding, proves
t+1≤E=(PW+r(b−s)−rP)/2. Thus E−A<7.795.

## Depth

If three longitudinal intervals shared an interior point, their
starts would differ by <1. The stair bounds imply their transverse
start spread is <(a+b−2P+r)/P<1.628. Three disjoint unit intervals
would require spread ≥2. Sort by t: the first and third of each
successive triple have disjoint interiors, else all three share a
point. Each alternating subsequence therefore has ≤7 units. This
pays for the whole launch, not merely the room at the turning tip.

Replay with standard Python 3 and assertions enabled:

    sha256sum -c SHA256SUMS && python check.py | cmp - receipt.json
