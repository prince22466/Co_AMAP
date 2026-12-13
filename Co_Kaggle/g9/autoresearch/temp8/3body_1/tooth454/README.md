# Why a flat return can lose a seat even beside an open wall

**No real target read, no fit, no gain.** A synthetic nine-seat stair fits; replacing all nine by squares parallel to the stair's mean direction fits **at most eight**, even at the original wall. The replacement can use arbitrary centers in the specified tooth chamber. This does not test other bearings, other staggers, moving terminals, or actual n454 geometry.

**Lead, not input poses.** In the n413→454 transition of `research_astra_solver/newseam/gates.json` (SHA-256 6705c29ae3ba95b08d558f2df30762bd476c32a5a9834aae6a5996bf2e5a3c9b), the alternating path 68–443–24–399–2–223–410–0–334 has eight oblique/co-bearing forward/backward links, with axial links 417–68 and 415–334 at its ends. Their outward depths are classed >.62, with absolute tangential offset ≥.28. Those are coarse classifications of inferred correspondences and near-contacts, **not** exact positions, a guarantee of one wall, or evidence of an empty runway. The earlier study tested predictability of growth to n542; here only the sign/depth pattern motivates an independent analytic substitution. A zero-stagger sketch with slope .30 is not representative: its backward depth is only about .474.

## Physical control

Use unit vectors u=(c,s)=(12,5)/13, v=(s,−c), a=.26, L=1−a, h=(c+s)/2. All nine units have axes u,v. In this basis their centers are

    U_j=(−Lj,j) for j=0…4,     V_j=U_j+(a,1) for j=0…3.

Different integer v rows are disjoint in their interiors. In row j≥1 the centers U_j and V_{j−1} are exactly one u apart. V_j has outward x-depth s+ac=.624615… from U_j, and c=.923076… from U_{j+1}; y offsets are as−c and s respectively. The tight x wall is W=h+s+ac=1.2784615… because s−Lc<0. Fixed world-upright terminals, written in world x,y, are A=U_0+(.63,1+h) and B=U_4+(.63,−.9875). They both clear W. A's bottom edge touches U_0's top vertex and clears every other seat. B's lowest v coordinate is 4.5 because .63s+.9875c=1+h; it touches U_4 (contact at relative u=.63c−.9875s−(c−s)/2, within ±.5) and clears the entire chamber inventory. A and B have disjoint y intervals.

## Common chamber and return limit

Let R=√(1+L²), N=(u+Lv)/R=(P,−Q), T=(−Lu+v)/R=(−Q,−P), H=(1+L)/(2R), b=−a/(2R). Coordinates below are along T,N, in that order. Keep the old T extent [−H,4R+H], the x wall, and both terminals. The rear boundary is the actual lower outline of the stair. At coordinate z in this extent it is

    f(z) = max(b−(z−z_j)/L, b−L(z_{j+1}−z))
    when z_j ≤ z ≤ z_{j+1},  z_j=jR+H,  j=−1…3.

For the short initial segment z<z_{−1}, use f(z)=b−(z−z_{−1})/L. Indeed U_i is at (iR,0), and its u,v lower faces require N≥max(−R/2+L(z−iR), (−R/2−z+iR)/L). Successive lower faces meet at z_j,b; overlapping T projections use the smaller lower endpoint. V_j never extends below this outline: its N coordinate is 1/R and radius H, so 1/R−H>0. We allow all space **above** f up to the wall, not just the original nine units' footprints.

For a T,N parallel return, write its rectangle [t,t+1] × [n,n+1]. If its T span meets a peak at z_j, n≥b. Otherwise the span lies between two peaks at distances α,β from its ends, α+β=R−1; hence

    n ≥ max(b−α/L, b−Lβ) ≥ b−L(R−1)/(1+L²) > −.222.

The initial segment is shorter than one. In particular n≥−.25, and P(n+1)−Qt≤W. For the arithmetic, 1.24402<R<1.24403 by squaring; .97078<P<.97081, .23990<Q<.23993, .69933<H<.69936 and −.10451<b<−.10449 follow by substitution.

* **n≥.75:** t≥(1.75P−W)/Q>1.75. Even at t=4R+H−1<4.676, n≤(W+Qt)/P−1<1.48. Thus all these units overlap in their N interiors and require disjoint T intervals; only three fit to 4R+H<5.676.
* **−.25≤n<.75:** these also require disjoint T intervals. A sixth would start at t≥5−H>4.300 and t≤4R+H−1. It must intersect B. In T,N, B's center is (4R+.9875P−.63Q, .63P+.9875Q), with both radii (P+Q)/2. Its lower endpoints are <5.18 and <.25, its upper endpoints >6 and >1.45, so both projections overlap strictly. Relative to U_4 let r=t−4R; −.677<r<−.300. On world x the return has extrema Pn−Q(r+1)<.74 and P(n+1)−Qr>.72, overlapping [.13,1.13]. On y its maximum −Qn−Pr>0. Its minimum −Q(n+1)−P(r+1) is <−.4875: if t≤z_3 the interval contains that peak, so Q(n+1)+P(r+1)≥Q(1+b)+P(6−H−4R)>.50; if t>z_3 use .75Q+P(1+H−R)>.61. This overlaps [−1.4875,−.4875]. No separating axis remains.

Hence at most 3+5=8 flat returns. The open-wall assumption is favorable and only B was needed for this upper bound. No claim of attaining eight.

**Counterfactual scalar check.** n454 S13 table 21.793975876594065 vs an old reported scalar 21.793495516186116 (`gaps.csv`); applying the 1+10⁻⁷ guard once to proposed widths, that match would save ~.00002244215 on n454 alone. The verified scalar-envelope method in `../diagonal_price` gives ~.00330610 and ~.00356856 at hypothetical decrements .026 and .027 over 453,454,497,542,590,639 (deduplicated); neither is a credible measured contraction here. No actual extrapolation or production test.
