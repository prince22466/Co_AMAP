# n67 → n68: a two-lane material exchange loses on integer registry

**Stop before fitting.** At W=8.780, the proposed exchange would leave 51 upright squares and switch the role of two diagonal tracks twice to gain an eighth sparsely spaced tilted tile. The unchanged stair pitches, corner caps and slot spacing permit **at most eight**, not the needed nine, densely spaced tilted tiles. Thus this geometry tops out at **67 even in a relaxation**; no n68 positions or score were generated. This does not exclude other exchanges, bearings, cap designs, bank deformations or n68 itself.

## What's actually in n67

The source has two opposite triangular stair banks (7+6+…+1=28 upright units each), a single upright unit at each of the other two corners, and **nine diagonal squares in one straight train**, not a 3×3 core. The n67 CSV matches the nominal width 8+1/√2 material to <1e−8 in every center coordinate. Merely straightening another 12 tiles between the opposite box corners cannot work if every center lies on the box diagonal: each of the ten interior diagonal chords is ≥1. An end square of folded bearing θ consumes at least (w+1/w)/√2 ≥√2 from the corner to its inner face, with w=cosθ+sinθ, by wall support and its central chord. That restricted width requirement is 2+10/√2 ≈9.0711.

## Recasting a full bank edge

Consider a *new nominal construction* in [0,W]², anchoring the original triangular bank shapes to their outside corners. Peel the seven innermost NW stair tiles and rebuild the entire diagonal train. This keeps 21 NW bank tiles, 28 SE, and two opposite corner caps (51 uprights total). All new tiles have exact 45° bearing. Let s=(x+y)/√2 run along the diagonal, t=(y−x)/√2 across it, P=√2 and a=(W−8)/√2−1/2. In this frame each new tile is an axis-aligned unit square; the opposite upright bank teeth are diamonds.

Put the densely spaced track at t_L=−a on the lower side and t_H=a+1/√2 on the upper side. These are the levels whose relevant outer face just clears the corresponding tips at any longitudinal phase. When the lower track is dense, the upper sparse track is at t_A=1+t_L; when the upper is dense, the lower sparse is at t_B=t_H−1. This one-unit normal separation permits overlapping longitudinal projections between the intended companion tracks.

* Upper sparse windows A_i have centers r+iP, i=0,…,6, where r=(W−6)/√2. These are the peeled tip phases.
* Lower sparse windows B_{i+1/2} are half a pitch later, at r+(i+1/2)P (i=0,…,5); these are recesses between the retained SE-bank tips.
* The zigzag bank support bounds each specified window halfwidth by δ=2a+√2−3/2 = **.0173001410…**. To see the bound, the nearest retained upper-bank diamond tips lie halfway to either side of an internal A window at level a+1/2+1/√2. The A entrant's upper edge penetrates that level by e=1−2a−1/√2>0. Its center must therefore stay at least 1/2+e in longitudinal distance from either tip (the diamond boundary here has slope ±1). The available halfwidth is P/2−1/2−e=δ. The lower B windows have the same formula with the sign reversed. At the two end A windows one neighboring tooth is absent, but the outer square wall gives precisely the missing bound: s≥1+t_A on the left and s≤W√2−(1+t_A) on the right, with r−(1+t_A)=δ. No infinite-bank approximation gives away a false finite-end obstruction.

## Two switches really do add one sparse slot; the dense count doesn't survive

Choose two distinct switch indices 0≤i<j≤6. Use A_0,…,A_i, then every B_{i+1/2},…,B_{j−1/2}, then A_j,…,A_6. This demands eight sparse units instead of seven. Consecutive sparse windows across a switch stand only P/2 apart. Switching a dense track there costs nominal extra longitudinal gap 1−P/2; ignoring the discrete tooth registrations, the available dense-center span exceeds the nine-unit / two-switch requirement by **.00258…**. That encouraging sign is not a fit.

Each same-side adjacent sparse pair within one track is <2 apart even after both end displacements δ. A dense tile whose normal separation from them is <1 therefore cannot insert between them. The two A endpoint windows plus the walls prevent any further upper dense tile before A_0 or after A_6. The lower dense tile's allowable center range between the two upright caps is [s0,s1], s0=1/2+√2 and s1=W√2−s0: the cap is a diamond in this frame, and the lower dense center's normal offset is <1/2, requiring longitudinal separation at least 1/2+1/√2 from its center. We get **three generous** dense-center intervals:

    left lower:   [s0, r+(i+1/2)P−1+δ]
    middle upper: [r+iP+1−δ, r+jP−1+δ]
    right lower:  [r+(j−1/2)P+1−δ, s1].

Use max(0,1+floor(hi−lo)) per interval. This allows different boundaries simultaneously to use their most favorable extreme displacement, ignores collisions between dense tracks and uses no full-packing optimizer. The sum is **≤8 for all 21 index pairs**. To get nine even in this relaxation would require window halfwidth ≥3/2−√2 = **.0857864376…**. The first pairs to reach it would be (1,3) with counts 2/2/5 or (3,5) with 5/2/2. The shortfall **.0684862966… is in permissible longitudinal registry halfwidth**, not an inferred literal bank displacement, nor proof that broadening it would create feasible units. This is the reason not to spend a nonlinear solve on those phases.

## Replay

From this directory, standard Python:

    PYTHONDONTWRITEBYTECODE=1 python proof.py ../../../s13.csv | cmp - receipt.json

The checker stops coordinate parsing at n67, verifies the full source hash and nominal layout, and enumerates 21 pairs and every allocation of nine dense units between the three intervals using exact quadratic-field arithmetic. Receipt SHA-256: 702b40d226c6ec78957fc77f211499b8530b4a22a4e1c4172adfe71b652db75b.
