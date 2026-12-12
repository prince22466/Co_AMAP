# A seven-seat corner module loses one to its retained neighbor

**A sharp 6 in the proposed return region, not 370 overall.** This is an analytic synthetic construction at W=19.720. It uses no source layouts, external poses, placement solver or real fit. It is not the earlier n371 donor splice/insert method. Touching is allowed.

## One host and one exchange

Write h=.720, d=1/√2. In [0,W]² fill each NW column [i−1,i] × [i+h,W] with 19−i uprights, i=1,…,18. Reflect across x=y for SE. The two banks contain 342 units. Add upright SW and NE corner caps, and 25 diamonds at (t,t) with t=1+a+(j−1/2)d, j=1,…,25, 0≤a≤W−2−25d. Each diamond has L1 radius d. Adjacent diamonds are separated by 2d in L1. The banks satisfy |x−y|≥h>d; the SW and NE cap L1 clearances to the closest centers are d+2a and d+2(W−2−25d−a). The end diamonds are inside the walls. Thus **369** fit throughout the slide, with the bank outer cells reaching all four walls.

Replace the SW cap, diamond 1, one NW seat and three SE seats (including the borrowed two-unit outer column) in R=[0,3.72] × [0,2.72]. The NW lower-left is (0,1.72), the SE ones (1.72,0),(2.72,0),(2.72,1). All six are entirely inside R. The target needs seven returns. Seven fit in **empty** R: the 2.72 square with four upright corner units and a centered diamond (closest corner distance h>d in L1), plus two uprights stacked in the last column. This empty control is not a packing against the retained rail.

## Why no seven returns work

Use center coordinates (X,Y) shifted by (−.5,−.5), so 0≤X≤2.72, 0≤Y≤1.72. All return squares are unit, any bearing, entirely inside R. Different centers must be at least one apart by their incircles.

1. **At most four in the two side strips.** At each corner of the center domain take the adjacent .846 × .860 rectangle. For two centers in the same one, reflect to the lower left. Let z be the smallest of their four coordinates and choose the unit attaining it. Its physical wall half-width (c+s)/2 is ≤.5+z, where c,s are absolute cosine and sine of its bearing. It contains a concentric upright square of half-width 1/[2(c+s)]≥1/[2(1+2z)]≥.5−z. Center differences are ≤.846−z and ≤.860−z. Hence the other center's distance to that inner square is ≤√(.346²+.360²)<.5, violating its incircle. The four rectangles cover both full side strips.
2. **At most two in the middle.** Here .846≤X≤1.874. In shifted coordinates diamond 2 has both coordinates b=.5+a+1.5d in (1.560,1.603), over the entire slide. If Y≥.946, then |X−b|≤.757 and |Y−b|≤.657. Even the far corner (.757,.657) is at distance (1.414−d)/√2<.5 from the filled diamond: the perpendicular foot is on the sloping segment since .100<d. Smaller absolute offsets are no farther by reflection and coordinate monotonicity of the filled L1 ball. The entrant's incircle would hit the diamond. Therefore Y<.946. Any consecutive horizontal gap in X order exceeds .324 since .946²+.324²<1.
3. If there are three middle centers, the second and third have X>1.170. There |X−b|≤.433. With Y≥.702 also |Y−b|≤.901, and .433²+.901²<1 violates the incircle pair with diamond 2. Thus both have Y<.702, forcing their horizontal gap >.712. The total span would exceed .324+.712=1.036, but only 1.028 is available.

Only the true second diamond and the region walls were needed for the upper. This is stronger input than a center-disk relaxation alone. Thus 369−6+6=369 is sharp for this exchange; moving later rail seats, enlarging the region or other n370 layouts are not excluded.

**No score gain.** S13 scalars: 369 at 19.707106781186589, 370 at 19.753204860441368. Compared to the prior diagonal scalar envelope, a hypothetical 370 at 19.720 after the common 1+10⁻⁷ guard would save ~.00411224 over 370,409,450,494,539,636. The actual 369 is wider than its baseline. No lift or submission.

Replay the arithmetic: `python3 -B check.py`. For the counterfactual only, in the sibling `diagonal_price` directory use the pinned scalar table (SHA-256 241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72):

    python3 -B - <<'PY'
    import check as x
    L=x.read('../../s13_scalar_spans_only.csv')
    B=x.table([x.module(n,L[n]) for n in x.TARGETS if L[n]<(x.isqrt(n)+1)*x.T])
    print(x.gain(x.lookup(B),x.incremental(B,[x.module(370,19720*x.T//1000)])[2],True))
    PY
