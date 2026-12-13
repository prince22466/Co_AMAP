# Fixed T5 corner in the n148 proposal: no first return

**Metadata, not a new layout read.** The owned `research_astra_solver/sitepairs149/README.md` reports n148 at 12.656854249492391 on all routes: a solid 8 by 8 tilted 45° and four upright T6 banks of 21. The scalar table rounds to 12.656854249492390. Keep the solid centered in a square of side W and assign each bank to the corner triangle X,Y ≥ 0, X+Y ≤ M = W − 4√2 in local inward wall coordinates. The solid has boundary |u|+|v|=4√2 about the center. For independence, the proposed banks must also stay in their own half-box (X,Y ≤ W/2 for all points); the exclusion below does **not** need that extra constraint.

**Fixed inner assumption.** In one corner retain exactly the upright T5 footprint comprising [i,i+1] × [j,j+1], nonnegative integers i+j ≤ 4. In the full triangle with M < 7 not even one additional unit square, anywhere and at any angle, can avoid it. Touching is permitted.

Fold the extra square's orientation to c ≥ s ≥ 0 with c²+s²=1. Its wall half-width is t=(c+s)/2 and its support along (1,1) is c. Its center obeys X,Y ≥ t and X+Y ≤ M−c, hence 0 ≤ k=floor(X) ≤ 5. At that column T5 requires Y ≥ 5−k (the physical wall suffices for k=5). Set x=X−k, y=Y−(5−k). Then 0≤x<1, y≥0 and x+y<2−c.

In these local coordinates the southwest quadrants at A=(1,0) and B=(0,1) are occupied by T5 or outside the physical walls: their global tips are (k+1,5−k) and (k,6−k). At k=5 the A quadrant is entirely below the bottom wall, and at k=0 the B quadrant is entirely left of the left wall. Thus the same inequalities apply even at the ends. An axis separating the square from an unbounded southwest quadrant is a coordinate axis or a square face normal in the nonnegative quadrant (these are the edge normals of the Minkowski sum). Apart from axial coincidences, the latter is (a,b)=(c,s) or (s,c), with support 1/2. For A the alternative x≥1+t is impossible; for B so is y≥1+t since y<2−c≤1.293. Therefore both must hold:

    A: y ≥ t  or  ax+by ≥ 1/2+a
    B: x ≥ t  or  ax+by ≥ 1/2+b.

If both axial conditions hold, x+y+c≥2c+s≥2 (minimum at the endpoints of the folded angle interval). If a normal requirement with right side 1/2+c holds, x+y+c≥1+1/(2c)+c>2. Otherwise the normal requirement with right side 1/2+s must be used together with the axial condition forcing the coordinate bearing the smaller coefficient to be ≥t. This yields c(x+y)≥1/2+s+(c−s)t=1+s−s²≥1 and x+y+c≥1/c+c≥2. Every case contradicts x+y<2−c. At M=7 the original T6 fits, so the one-entrant threshold is sharp for this footprint.

**Counterfactual only.** At M=6.988, a full 21-seat bank would also pack 42 by reflecting across the hypotenuse into the complementary triangle, versus scalar n42=7. For W=6.988+4√2 rounded **up** to 12.644854249492381, a 148-seat success would have saved ~0.00098629 directly, ~0.00435094545 over 147,148,173,200,229,329,366,633 together under the old diagonal envelope with a factor 1+10⁻⁷ applied once per resulting width. Pricing n42 alone gives ~0.00185153, separate from that n148 projection. No seats, scores or lifts were achieved. Moving the inner bank, changing the grain or allowing different footprints remains open.

Reproduce the conditional scalar prices only from `research_astra_solver63/diagonal_price` (pinned scalar SHA-256 241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72):

    python3 -B - <<'PY'
    import check as x
    L=x.read('../../s13_scalar_spans_only.csv')
    B=x.table([x.module(n,L[n]) for n in x.TARGETS if L[n]<(x.isqrt(n)+1)*x.T])
    M=6988*x.T//1000
    for n,W in [(148,M+x.isqrt(32*x.T*x.T)+1),(42,M)]:
        print(n,W,x.gain(x.lookup(B),x.incremental(B,[x.module(n,W)])[2],True))
    PY
