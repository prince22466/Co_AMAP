# n41 — what breaks after switching both supports?

**No n41 offer.** This is a separate short-chain obstruction, not an extrapolation of the prior Bernstein proof. It drops #29 and #31 entirely, so the first #29–31 handoff is free. The second handoff #27–30 cannot genuinely turn transverse within the scope below. It would require **V₃₂−V₂₆ ≥ 2.906**, whereas the surrounding supports force **V₃₂−V₂₆ ≤ 2.903988479** even at w=6.92670 (slightly above S13). Board context e6b961a.

Consequence: if the new #27–30 arrangement brings the old common-axis separation |N₃₀−N₂₇| down to ≤1, it must **still exceed 0.80**, and every actual separating normal of that pair must be more N-like than V-like. A tilted, still longitudinal contact in that remaining range is not ruled out. Nor are other topologies. The branch is parked.

## Scope and physical control

Relative to the admitted S13 coordinates with (6.926693094468808/2, same) added, let each of 14 centers move independently within Euclidean radius **0.10**:

- Upright: #8,25,23,19,15,10.
- Lower bearing α: #26,32,34. Set t=tan(α/2)∈[.304,.354] (33.8185°–38.9879°).
- Upper bearing β: #36,37,39. Set z=tan(β/2)∈[.248,.304] (27.8567°–33.8185°).
- #27 and #30 have independently arbitrary bearings. The remaining 27 squares have no restrictions here and are not needed in the proof.

trial/detached_4.csv calibrates the intended pair of changes on **only four** hard units. In the incumbent lower-bank frame (N,V), displace #27 by (−.001,−.087), #29 by (−.002,−.006), #30 by (.002,.087), and #31 by (.001,.006). Both former N gaps become .997. The new V gaps are 1.000949429 and 1.004068550. The four units fit their original wall box at 6.921693094468808, move by at most .087023, and clear all six SAT tests by >.0009. All four v20 parser routes accept their stored bytes. This control demonstrates that both switches are geometrically possible in isolation, not that any surrounding units or a full n41 can be restored. In particular these shifts are outside the previous .065 neighborhood.

## 1. The walls limit the space between #26 and #32

Set N=(c,s)=(cos α,sin α), V=(−s,c); X=(d,e)=(cos β,sin β), Y=(−e,d). A subscript denotes the projection of a center. Write k=cos(α−β), r=sin(α−β), K=(1+k+r)/2, j=(d+e)/2.

roles() in post.py checks the following relations with all SAT branches allowed. The supports at the walls are inequalities, not fixed centers:

1. #8 is upright with x₈≤w−.5 and y₈≥.5. Separation of #8→26 on V forces V₂₆ ≥ −s(w−1)+c+.5.
2. #32→34 increases V by at least 1. The mixed contact #34→39 increases V by at least K, since its possible axes are V and Y, its N advance is strictly negative, and Y=rN+kV. Thus V₃₉ ≥ V₃₂+1+K.
3. The four-step upright rail #25→23→19→15→10 enforces x₂₅≤w−4.5, and y₂₅≤w−.5 by the top wall. The two steps #37→36→25 on X give X₃₇≤Z=d(w−5)+e(w−1)−1.5. The left wall x₃₇≥j then gives Y₃₇≤J=(dZ−j)/e.
4. #39→37 on Y implies Y₃₉≤J−1. The center guard gives x₃₉≥1.39. Thus V₃₉=(cY₃₉−r x₃₉)/d ≤ (c(J−1)−1.39r)/d.

Combining, V₃₂−V₂₆ ≤ 3−Δ, where

    Δ = 5+c F+s G
    F = 1+(d−e)/2 − (J−1+1.39e)/d
    G = (d+e)/2 − (w−1−1.39).

The script bounds ∂Δ/∂α=−s F+c G below −.9747, so the least Δ is at t=.354. Rational interval evaluation in 2,240 z subintervals proves Δ≥.09601152186. The box is padded on the top and right to w=6.92670; no assumption of touching either wall is made.

For the six outer SAT choices the guard evaluates exact rational half-angle midpoints every .001. Unit-axis derivative norm is ≤2, so the error allowance is .001 times the nominal Manhattan center difference plus 2×.10 for center motion. Mixed axis/upright supports are also relaxed downward by .001. All excluded alternatives miss by >.0592. The #34→39 N advance remains below −.0274. The upright rail cannot cross transversely or reverse longitudinal order within the center guard.

## 2. Arbitrary rotations cannot fit the transverse chain

The same projection check independently gives

    |N₂₇−N₂₆| ≤ .264,   |N₃₂−N₃₀| ≤ .326,
    V₂₇ > V₂₆,           V₃₂ > V₃₀,        V₃₀−V₂₇ ≥ .570.

Let the absolute folded deviations of #27 and #30 from α be p,q∈[0,45°]. Define h(a)=(1+cos a+sin a)/2. For an axial unit next to one of deviation a with N offset ≤b and a positive V advance, all four unsigned SAT axes give the lower bound

    E(a,b) = min{ h(a), (h(a)−b sin a)/cos a, (h(a)−b cos a)/sin a }.

A zero denominator means that option cannot separate. The common N separator is impossible since b<1. The two endpoint advances are at least E(p,.264) and E(q,.326).

For the middle pair its true relative folded angle is at least |p−q|, even for opposite signs, so its support is ≥H=h(|p−q|). Call a separating axis V-like if its absolute V component is at least its absolute N component. For an axis contributed by deviation a∈{p,q}:

- With |ΔN|≤1, a V-like separation requires ΔV≥(H−sin a)/cos a.
- With |ΔN|≤.80 a more N-like separation requires ΔV≥(H−.80 cos a)/sin a.

The smallest of these four quantities, maximized with .570, bounds the middle step for either a transverse release with |ΔN|≤1 or any release with |ΔN|≤.80. Adding both endpoints and minimizing **jointly** over p and q gives ≥2.906. The rational checker covers both half-angle tangents in [0,.414214] by 3,336 dyadic rectangles, depth ≤18. It relaxes numerators and denominators independently in the conservative direction; for H it uses the distance between angle intervals or 1 for intersecting intervals. Minimum certified lower bound 2.90600384357. This exceeds the outer capacity. No LP result, sampled infeasibility or prior n41 certificate enters the proof.

## Replay


Extract `n41_close_evidence.tar.xz` into `autoresearch/temp8/dotty_1` from G9 first. SHA-256: `7d76281a718f9b66d05536e308b49c870c883d7c44b61beb844ced232b13811e`.

From G9 with the pinned evaluator (in the scratch root set D=dotty_1/astra63_post41):

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    D=autoresearch/temp8/dotty_1/astra63_post41
    M=autoresearch.temp8.dotty_1.astra63_post41.post
    python -m "$M" "$D/trial" --verify --certificate-only
    python -m "$M" "$D/trial" --verify
    python -m "$M" "$D/replay"
    python -m autoresearch.temp8.dotty_1.target318.witness_audit "$D/replay"

The first command uses only the standard library and the local S13 data. The full replay also checks the detached control and its recorded hash. No submission generated.

