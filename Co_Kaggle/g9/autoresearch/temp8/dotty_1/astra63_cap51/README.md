# n51 — an unlabelled inventory obstruction in the moving corner banks

**No score offer.** The 34 upright corner seats in S13 admit at most **15** further 45° unit squares at any side below

    w* = (16 + 5√2)/3 = 7.69035593728849…

The 17 tilted centers are not kept near their old locations: they can be rearranged globally, with arbitrary labels, phases and contact changes. At the material gate 7.685355937288498 the bound **49 = 34+15** is attained by a new 5+5+5 arrangement. S13 n51 is 7.690355937288498. This is a sharp conditional capacity result at the gate, not a bound on all possible n51 configurations.

The bound at the gate also applies to independent bearing errors of ±.037° on every upright and diamond. As a result, retaining these 34 near-upright seats requires **at least two** of the other 17 to depart that diamond-bearing tube; changing only one leaves 16 forbidden near-diamonds. A different corner footprint is another way out. No outside poses, fitting escalation or upload. Board context 94d14e0.

## Scope of the seats

Let a corner's outer row start at that corner, with all further rows also left-justified in the local inward coordinates. The four lists of row lengths, from the horizontal wall inward, are:

- bottom left (2,1); top right (2,1)
- top left (4,3,2,1)
- bottom right (5,4,4,4,1).

The slot with zero-based offsets i,j has nominal distances i+.5 and j+.5 from its corner's vertical/horizontal walls. Each such center can move by **±.30 independently in both coordinates**, relative to the gate box or a test width between the gate and w*. For narrower realizations the gate box may be used for registration. No constraint at all on diamond centers beyond actual feasibility. The source mapping is verified directly and saved in trial/receipt.json.

Use a padded width w=max(test width, 7.69035593728849), in the range [7.69035593728849,w*). The slot displacement allowance in this box is conservatively enlarged to .31. In each row the transverse offsets of consecutive upright units differ by ≤.62<1, so their longitudinal spacing is at least 1 and their order cannot reverse. The same holds in columns. Starting at the actual wall, each center's inward distance is therefore **at least** its nominal distance. Every upright thus covers the small rectangle

    [i+.31,i+1] × [j+.31,j+1]

in inward wall coordinates. The rectangles alone, not the rest of the upright material, suffice for the exclusion.

## Five regions, with no inherited support graph

Write r=√2 and rotate to u=(x+y)/r, m=(x−y)/r, T=rw. For disjoint diamonds either |Δu|≥1 or |Δm|≥1. The occupied rectangles and padded box are symmetric under u↦T−u, m↦m. No symmetry of the candidate packing is assumed. The checker establishes on the left half u≤T/2:

    u>2.4;  −1.6099<m<1.20
    m≥−.61             ⇒ u<4.86
    m≥ .39             ⇒ u<3.86
    u≤2.86             ⇒ m<.77
    4.61≤u, m<.39     ⇒ m<−.30.

For the other half replace u by T−u. These statements come from **127 leaves** excluding seven closed zones. Each leaf checks a wall or a single guaranteed rectangle. For a rectangle [x,X]×[y,Y] strict diamond overlap follows from all of

    r x−1 < u+m < r X+1,          r y−1 < u−m < r Y+1,
    (r(x+y)−1)/2 < u < (r(X+Y)+1)/2,
    (r(x−Y)−1)/2 < m < (r(X−y)+1)/2.

These are the four unsigned separating-axis tests. All leaf arithmetic is integer on a 10⁻¹⁴ scale. The checker brackets r by adjacent ticks and w by 7.69035593728849 and 7.69035593728850. It shrinks each open exclusion interval by 40 ticks inward, exceeding the error from replacing r and w by lower endpoints: each coordinate has error ≤1 tick and magnitude <8, so even the two-coordinate expressions have error <11 ticks. The exact height threshold itself is tested algebraically, not by comparing two rounded floats.

Divide the remaining centers into:

- **A:** m<−.61, spanning the box.
- **B left/right:** −.61≤m<.39, one region on each side.
- **C left/right:** m≥.39, one region on each side.

Within each band the m difference is strictly below 1. Hence u spacings are ≥1. Since T<10.88, this caps A at 7, each B at 3 and each C at 2. The sum 17 is only an initial upper bound; it does not establish coexistence.

## Why even 16 cannot coexist

Assume one end is full: three B centers and two C centers. Use u counting from that end and order centers within each band. Then B₁ and C₁ both lie between 2.4 and 2.86, so m(B₁)≤m(C₁)−1<−.23. The occupied point (1,2), from source #42 in the left frame, is at (3/r,−1/r). Its m distance from B₁ is <.5. To avoid containing that point in its interior, B₁ must have u≥3/r+.5, so

    u(B₃) ≥ 3/r+2.5 > 4.61.

The zone test gives m(B₃)<−.30. It follows that 3.31<y(B₃)<4 and x(B₃)<w−4−.31. Thus the guaranteed rectangle of #28, whose left face x=w−4 runs from y=3.31 to 4, forces x(B₃)≤w−4−1/r. Consequently

    m(B₃) ≤ r(w−4)−1−u(B₃) < (5−w)/r+1.5.

The strict inequality is exactly (3w−16)/r−5<0, or w<w*. This is where the threshold enters.

Suppose A contains at least six. Its third center A₃ from that same end has 4.4<u(A₃)<T−5.4<5.48. Therefore |u(A₃)−u(B₃)|<1 and m(A₃)≤m(B₃)−1<(5−w)/r+.5. The point (2,w−3), from #16, is occupied and has coordinates ((w−1)/r,(5−w)/r). Because m(A₃)>−1.6099, the absolute m distance is <.5. The only possible u side is

    u(A₃) ≥ (w−1)/r+.5 > 5.23.

This is the simultaneous obstruction:

1. With seven A centers, A₃ must instead be below T−6.4<4.48. Neither end can be full: at most 7+4+4=15 diamonds.
2. With six A centers, two full ends would put the third center from either end above 5.23 in its respective coordinates. Those distinct centers would be less than T−2·5.23<1 apart. At most 6+5+4=15.
3. With five or fewer A centers, the initial count already gives at most 5+5+5=15.

No requirement on which old diamond plays any of these roles is used.

## Allowing independent angular errors at the gate

For |δ|≤.037° a unit square contains a concentric square at its nominal bearing of side 1/1.00065, since cos δ+|sin δ|≤1+|δ| in radians. Keep these inner squares, scale everything by 1.00065, and pad. The gate becomes 7.690351418647736, still below w*. The rescaled corner offsets including the original ±.30 remain below .31, checked with fractions. The preceding argument now applies. No change of the competition unit side is used to score anything.

## Sharp physical calibration

Independent construction in trial/belt_49.csv. Use 34 upright seats, wall safety 2×10⁻⁷ and pitch 1.00000015. In (u,m), take these seven left-hand centers:

    (2.440,−1.390) (4.000,−1.510)
    (2.625,−.382)  (3.628,−.434) (4.631,−.434)
    (2.625, .624)  (3.628, .572)

Reflect them through u=T/2, then add a single center (T/2,−1.510); the build width is gate−.000002. Thus A is **2+1+2**, in place of the old seven-unit belt, and both ends fill B+C. All 1,176 projected polygon pairs clear by >1.49×10⁻⁷; every pair involving a diamond clears by >.0011118. The four v20 routes yield worst side **7.6853535372884978**, with no center expansion. The physical result is 49, not 50 or 51, and is only a capacity control.

## Replay


Extract `n51_evidence.tar.xz` into `autoresearch/temp8/dotty_1` from G9 first. SHA-256: `b484995c9225bc22dc0a4a0bb24c00ba09d00cdbdf600fcfab9a9496ee10bcdf`.

From G9 with the pinned evaluator (in the local scratch root set D=dotty_1/astra63_cap51):

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    D=autoresearch/temp8/dotty_1/astra63_cap51
    M=autoresearch.temp8.dotty_1.astra63_cap51.capacity
    python -m "$M" "$D/trial" --verify --certificate-only
    python -m "$M" "$D/trial" --verify
    python -m "$M" "$D/replay"
    python -m autoresearch.temp8.dotty_1.target318.witness_audit "$D/replay"

The first command uses only the standard library and local S13. The full replay checks all saved coordinates, parser results and hashes. No other count is proposed or reserved.

