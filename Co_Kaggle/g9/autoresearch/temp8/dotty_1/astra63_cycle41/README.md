# n41 — two angular banks, three opposed loads

**No score offer.** S13 is 6.926693094468808. With the projection conditions below, the side must exceed **6.92669309446880**, within 8×10⁻¹⁵ of S13. This covers all ordered common bearings 0 < β ≤ α ≤ 45° with these conditions. It is not a proof of global optimality. A separate exact local test shows where the conditions follow from physical positions without fixing the SAT faces.

The nearest contact reassignment, #29–31, leaves a parallel transmission path intact. At the single new upper bearing β=33.5° neither altered nor held state improves S13. All reported layouts are hard squares (no deformation or scaling). No outside poses, uploads, or fitting beyond this test. Board context d518c13.

## Physical control

The move switches #29→31 from the −N normal to +V, at the same two angles and movement budget as the held arm. The old N separation is explicitly made insufficient. Keep the 26 uprights and the lower bank's α=36.41900275°; change all five upper squares from β=31.56577901° to 33.5°. Solve each assigned chart once as a linear support problem, using a 16-sided movement envelope inscribed in radius 0.065 about the source centers. For the temporary 40 stage only, pay for the upper break by omitting #38. The full arms put it back and solve at 41, not by counting the vacancy.

| Arm | Actual count | Pinned side, decimal | signed gap on N | signed gap on V |
| --- | ---: | ---: | ---: | ---: |
| Held, #38 removed | 40 | 6.9204970003642043 | +1e−7 | −0.00294493 |
| Switched, #38 removed | 40 | 6.9205295655338683 | −0.04468105 | +1e−7 |
| Held, restored | 41 | 6.9286385072791688 | +1e−7 | −0.01952039 |
| Switched, restored | 41 | 6.9312371474836545 | −0.05931712 | +1e−7 |

All 780 or 820 pairwise SAT gaps and all walls exceed 9×10⁻⁸ in the assigned boxes. Decimal, Python repr, pandas round-trip and pandas default passed for all four saved files. Neither 40 has a free re-entry at the material gate **6.921693094468808**. For each, the inscribed-disk check excludes 105 rectangles; 22 possible rectangles are merged into one conservative hull. Six bearing arcs exhaust every remaining center, including after common translation at the gate. Opposite upright supports leave less than 0.0014 translation per coordinate. For every arc of half-width r the unit contains a concentric midpoint-bearing square of side 1/(1+r), with r bounded above via π<355/113. entry.py contracts the necessary union of all eight signed-axis SAT halfplanes per obstacle, always rounding outward. Integer scale 10⁹, 1.4×10⁻⁶ relaxed supports. Sine and cosine via 24 Taylor terms for |angle|≤1; accumulated coefficient error <4×10⁻⁸ per component, inside this relaxation. This aperture statement is about these fixed 40s only.

## Why the width is pinned

Let w be the box side. Axis letters below also denote the corresponding center projection, e.g. V₃₁=V·P₃₁. The lower bank #26–35 uses N=(c,s), V=(−s,c) at α; the upper bank #36–40 uses X=(d,e), Y=(−e,d) at β. Set h=(c+s)/2, j=(d+e)/2, k=cos(α−β), r=sin(α−β), K=(1+k+r)/2. An arrow on a given normal advances the center by at least the two half-supports added together.

**Lower route A.** #31→30→22 along N and #5→31 vertically give

    N₃₁ ≤ A = c(w−3)+s(w−4)−1.5
    y₃₁ ≥ 1+h.

**Lower route B.** #8→26→27 along V, #27→18 vertically and #31→30→27 along N give

    V₂₇ ≥ J = −s(w−1)+c+1.5
    y₂₇ ≤ w−4−h
    N₃₁ ≤ B = (w−4−h−cJ)/s − 2.

This path through **#30** exists independently of #31→29→27. Changing only #29–31 does not relieve it. #31→33→35→40 along V therefore gives **both**

    c V₄₀ ≥ U_A = 1+h−s A+c(2+K)
    c V₄₀ ≥ U_B = 1+h−s B+c(2+K).

**Counterload from the upper bank.** #40→39→38→24 and #37→36→25 along X give

    X₄₀ ≤ T = d(w−4)+e(w−2)−2.5
    X₃₇ ≤ Z = d(w−5)+e(w−1)−1.5.

Since x₄₀ ≥ j and e V₄₀ = c X₄₀−k x₄₀, we require

    e U_A − c(c T−k j) ≤ 0,     e U_B − c(c T−k j) ≤ 0.

**Independent lower route C.** #28→26→14 along N and #28 on or above the floor give N₂₈ ≤ D = c(w−1)+s(w−5)−1.5 and c V₂₈ ≥ h−s D. #28→29→30→32→34→39 along V requires c V₃₉ ≥ h−s D+c(4+K). Against it, #39→37 along Y and #40→39 along X imply

    Y₃₉ ≤ (d Z−j)/e − 1
    X₃₉ ≥ (e U_A + c k j + c²)/c².

Here V₃₉=k Y₃₉−r X₃₉. Since r≥0, the third necessary inequality is

    e c [h−s D+c(4+K)] + e r [e U_A + c k j + c²] − k c² [d Z−j−e] ≤ 0.

At S13 all three are tight to numerical precision. To first order their required widths change with (α,β), radians, at about (−.0994,+.0561), (+.1939,+.0446), (−.1028,−.1830), respectively. The opposed signs explain why a small collective turn cannot lower all three. The lower bound below does not depend on these derivative estimates.

## Exact two-angle certificate

It suffices to test w=6.92669309446880: a narrower box can be padded at the top and right. Substitute t=tan(α/2), u=tan(β/2) and P=1+t², Q=1+u². Express (c,s)=((1−t²)/P,2t/P), similarly (d,e) in u; k=cd+se, r=sd−ce. Multiply the first two inequalities by P²Q², the last by P³Q⁴. cycle.py constructs the resulting integer-coefficient polynomials (up to positive denominators) of bidegrees (4,4),(4,4),(6,8).

On [0,.415]², transform monomials to tensor Bernstein coefficients. For a degree m polynomial in one variable the (i,k) multiplier for x^k is .415^k binom(i,k)/binom(m,k), zero if i<k. Split alternately in u and t by integer de Casteljau halving. If all coefficients of any one residual are strictly positive the entire rectangle violates its inequality. The replay has 72,89,61 such leaves respectively and two leaves exterior to u≤t (shared boundary also covered by adjacent closed rectangles); maximum bisection depth 90. No open box remains. The exact leaf addresses are in trial/receipt.json. All of these bounds assume the indicated load inequalities, not proximity to incumbent angles or a search grid.

## A physical neighborhood without assigned separating faces

Take the lower-left-aligned S13 centers from the exact decimal input, adding 6.926693094468808/2. Allow independent Euclidean movement ≤0.065. Keep all upright orientations and allow t∈[.304,.349], u∈[.248,.304] (approximately 33.819°–38.478° and 27.857°–33.819°). Every physically admissible SAT choice is allowed. The following conditions then hold in the box padded to the certified side:

- A same-axis upright rail keeps its order: the center gap across the other axis is <1 and longitudinal ordering cannot reverse. The seven rails used to bound #5,14,18,22,24,25 are listed in corners().
- On 23 relevant links, the code checks all SAT signs. For each possible unit-axis projection, use a rational half-angle mesh of step 0.001, adding 0.001 times the nominal L1 displacement for between-sample direction variation (the axis derivative has norm ≤2), plus 0.130 for the two independent center movements. Half-supports are rounded down with the same angular allowance. Every excluded alternative is short by at least 0.00715, the closest being a transverse switch of **#30→27**.
- At #35→40 and #34→39 either V or Y may be the separating direction. The N advance on both is strictly negative. Since Y=rN+kV, separation on Y already implies V advance ≥K.
- At #5→31 a switch to N forces N₃₁ ≥ 3c+s+0.5 > A. At #30→22 an upright vertical separation only strengthens A: V₃₀ ≥ (h−s D)/c+2 and y₃₀ ≤ w−4−h imply s(N₃₁−A) ≤ w−4−3c−2s+2sc−s² < 0. At #38→24 a horizontal separation forces x₃₈ ≤ w−4−j, while y₃₈ < 5.033; hence X₄₀−T ≤ .5−dj+e(7.033−w) < 0. The guarded margins are >0.07370, >0.05507 and >0.01584 respectively.

So in this neighborhood a genuine improvement beyond rounding requires leaving the stated arrangement: for example, change a rail, interrupt a parallel carrying path, or break the common-angle assumptions. This is not a prohibition on unrelated topologies.

## Replay


Extract `n41_evidence.tar.xz` into `autoresearch/temp8/dotty_1` from G9 first. SHA-256: `63cdad55429bdf2fa4c1de07f6ebf1d8518b0547457e1a71fa9fe0fe7c5f7e62`.

From G9 with the pinned local evaluator (scratch root: change D to dotty_1/astra63_cycle41):

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    D=autoresearch/temp8/dotty_1/astra63_cycle41
    M=autoresearch.temp8.dotty_1.astra63_cycle41
    python -m "$M.cycle" "$D/trial" --verify
    python -m "$M.cycle" "$D/replay"
    python -m autoresearch.temp8.dotty_1.target318.witness_audit "$D/replay"

The verified archive includes trial/receipt.json and trial/four_route_audit.json. A replay recomputes the mathematical proof and all physical and free-entry checks from the stored bytes. Rebuilding the four LP examples may choose other tie points on another solver version. No optimizer failure is used as a certificate.

