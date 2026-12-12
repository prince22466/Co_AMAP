# n39 — two support rays, one limiting corner

**No score offer.** The 37.42524855° group is already at the minimum of an explicit local width bound. This remains true up to 5.15×10⁻¹⁵ of the stored value even if five critical tilted squares turn independently and switch separating faces within the neighborhood below. A coordinated change of the other eight angles produces **38** verified unit squares at **6.8057206830686554**, but the vacant site fits at most a square of side **strictly below 0.98849**. It is not a usable n39.

This is a scoped obstruction, not global optimality. No outside poses, fitting escalation or submission. The sole physical change, recorded after the mathematical selector in scope.json, is the upper-carrier turn described below.

## 1. What fixes the width

Coordinates are in a box [0,w]², with labels from the admitted S13 n39. Its four pinned v20 parser routes give L=6.810722083068654. Let A=(2,1) and B=(w−1,2). Only 13 labels are needed:

* Uprights #17,19 support A; #11,12 support B.
* Uprights #2,4,5,6 bound the ceiling. In particular P₆.x≤w−1.5 and P₆.y≤w−2.5.
* Five inclined centers follow two directed chains, #37→36→35→34 and #32→34. P denotes a center. Both terminate at D=#34.

At D's bearing b write c=cos b, s=sin b, n=(c,s), m=(−s,c), h=(c+s)/2. With the support conditions proved below,

    n·(D−A) ≥ 3.5,      m·(D−B) ≥ 1.5.

#6 lies up and right of D with 0≤P₆.x−D.x<1. The horizontal axis cannot separate them. Any separation on ±m implies vertical or horizontal separation since each positive term is bounded by the corresponding component. Thus at least one of these alternatives holds:

1. Vertical separation: D.y≤w−3−h. Expressing D.y as s n·D + c m·D, substituting the two chain bounds and collecting w gives

       w ≥ f(b) = 3 + (1 + c² + 4s + 2c)/(1 + sc).

2. Separation along n: n·(P₆−D)≥0.5+h. Combining the upper coordinates of #6 with the first chain gives

       w ≥ 4 + 4/(s+c) ≥ 4 + 2√2 = 6.82842712…

The second branch is the nearest apparent contact switch: the corner of #34 might slip left of #6. It is worse even before any other squares are restored.

**Exact minimum.** Let t=tan(b/2) in [0,1]. Then f=3+N/Q where N=4+8t+8t³ and Q=1+2t+2t²−2t³+t⁴. The derivative numerator is 8t P(t), with

    P = −2 + 4t + 6t² − t³ − t⁵.
    P′ = 4 + 12t − 3t² − 5t⁴ ≥ 4 + 4t.

There is exactly one interior minimum. A rational 170-step bisection and interval evaluation in elbow.py give b≈37.42524855260338° and

    6.8107220830686488516977794443517526346472
    < min f <
    6.8107220830686488516977794443517526346473.

This leaves at most 5.15×10⁻¹⁵ relative to the stored side, not a proof against microscopic decimal rounding changes.

## 2. Why independent bearings and face switches do not evade it

The following argument is geometric; it does not prescribe an active graph of SAT choices. For either chain, let O be its starting corner, and let uᵢ be tile i's forward unit axis: nᵢ on the A chain or mᵢ on the B chain. Let vᵢ be its perpendicular. If O belongs to the corresponding upright, the first tile is forward, and |vᵢ·(Pᵢ−O)|<1/2, then uᵢ·(Pᵢ−O)≥1/2. Otherwise O lies strictly in a tilted tile's interior, causing overlap.

For consecutive i→j use the mean orientation u and perpendicular v. Put X=u·(Pⱼ−Pᵢ)≥0, Tₖ=v·(Pₖ−O) for k=i,j, d=|bⱼ−bᵢ|/2, C=cos d, S=sin d. In this basis, the **maximum over all four SAT axes** is

    max(C X + S |Tⱼ−Tᵢ|, S X + C |Tⱼ−Tᵢ|).

It must be at least H=C(C+S), the total support. If |Tⱼ−Tᵢ|<C and X<|Tⱼ−Tᵢ| both terms are too small. Hence X≥|Tⱼ−Tᵢ| and the first term suffices. For either sign of the relative rotation,

    uⱼ·(Pⱼ−O) − uᵢ·(Pᵢ−O)
       ≥ H − S |Tⱼ−Tᵢ| − S |Tⱼ+Tᵢ|
       = H − 2S max(|Tⱼ|,|Tᵢ|).

So each hinge advances the directed projection by at least 1 whenever max|T|≤(C−S)/2 (and |Tⱼ−Tᵢ|<C). This telescopes to 3.5 and 1.5. It is a monotone obstruction for independent rotations, not just for seven equal bearings.

### A checked physical neighborhood

Allow the 13 centers above to move independently by **Euclidean distance ≤0.19** from the S13 positions in the lower-left aligned box. Keep those eight upright bearings; allow the five others arbitrary independent bearings in **[35°,40°]**. No restrictions on the other 26 squares. Test w between W=6.805721083068654 and L; a smaller actual packing in the same position neighborhood can be padded to W.

Nominal rail contact pairs #17→19, #11→12, #6→2, #6→5 and #5→4 cannot pass each other or separate sideways under these displacements. Their upright unit widths imply the two corner inclusions and #6 ceiling bounds. The x displacement from #34 to #6 lies in [0.13800363,0.89800364], y displacement ≥0.82093637. Interval projections of all six chain-site occurrences at all admissible mean angles give minimum forward >0.2852 and maximum |T|≤0.475166. Meanwhile (C−S)/2≥0.47771441. The rational checks use Taylor bounds, exact S13 decimal coordinates and the Euclidean projection radius. The preceding theorem thus applies to every such placement, including a different pairwise separating face.

### Wider angular chart at the material gate

Allow five independent bearings **[30°,45°]**, with the same corner and ceiling conditions, forward ordering, first transverse offsets below 1/2 and each consecutive pair in its own mean-axis strip |T|≤0.44 about its corner. No absolute translation radius is needed for this version. Here 2·0.44<cos 7.5°, and each hinge loses at most

    2 sin(7.5°) [0.44 − (cos(7.5°)−sin(7.5°))/2] < 0.0025.

Thus replace 3.5 and 1.5 by 3.5−3·0.0025 and 1.5−0.0025. The first branch loses at most 0.0025(3s+c)/(1+sc) ≤ 0.0025·2√2/(1+√3/4) < 0.004934410. It still forces **w≥6.8057876739**, above 6.805722083068654. The alternate branch still requires **w≥6.82312295**. A material improvement must leave at least one stated condition, not simply rotate the lower carrier in place.

## 3. Why test the other carrier, and what actually happened

For the joined upper bearing a and retained lower b, the incumbent-face path from #16 through 24→25→27→29 loads the right boundary. The path from #19 and #15 through 37→31→30→29 loads it from below. In the held-face selector these give the following three lower projections, with U=(cos a,sin a), V=(sin a,−cos a), δ=a−b≥0, Hδ=(1+cos δ+sin δ)/2:

    V·P₂₉ ≥ −w cos a + cos a + sin a + 3.5
    U·P₃₇ ≥ cos δ(2c+s+0.5) + sin δ(−ws+4s+c+0.5)
    U·P₂₉ ≥ U·P₃₇ + Hδ + 2

Combining with P₂₉.x≤w−2−(cos a+sin a)/2 yields other(a,b) in the script. At the incumbent this requires 6.81069126787 even without #34. Turning a from 43.71883683° to 44.25457994° opens this projected path at W, but the left brace through #20→26 is then limiting. The single **44.4°** change of #24–31 clears the signed 38-screen; the full signed 39-screen remains at the lower elbow's bound. These screens are necessary only for their selected faces. The physical result was tested separately.

* **38 actual hard units:** trial/rotated_38.csv, #34 omitted, exact side **6.8057206830686554** on decimal, float repr, pandas round-trip and pandas default routes. Polygon SAT on all 703 pairs gives minimum gap >1.99×10⁻⁷.
* **Subunit diagnostic only:** a side-0.98847 square at the nominal lower bearing fits with minimum clearance 3.89×10⁻⁶; its nearest three blockers are #35, #32, #6. The gauge is not included in the unit CSV.
* **Free insertion upper:** against these fixed 38, no additional square of side 0.98849 or larger fits anywhere in the gate box at any bearing. The search covers all placements of the entrant, including global translation of this tightly boxed 38. It does not claim that every possible different 38 has the same hole.

The upper certificate first excludes center rectangles by the necessary inscribed-disk separation (1+0.98849)/2. The remaining rectangles are merged into one conservative outer box. For each bearing interval with half-width r radians, a hypothetical square contains a concentric midpoint-bearing square of side at least 0.98849/(1+r). The code uses 355/113 as a rational upper bound on π and floors the resulting contained size. Each center rectangle is then rejected only when one retained square blocks **all eight signed SAT choices everywhere** on that rectangle; unresolved rectangles are bisected. Integer units are 10⁻⁹ with 6×10⁻⁷ downward relaxation of support thresholds. The center domain includes an extra 4×10⁻⁶ to cover translation slack (<3×10⁻⁶). Replay regenerates 34 continuous bearing arcs, 128 outer exclusions and 1,099 inner leaves. No grid samples or optimizer failure are treated as proof.

## Replay


Extract `autoresearch/temp8/dotty_1/n39_evidence.tar.xz` into `autoresearch/temp8/dotty_1` from G9 before replay. SHA-256: `10724de7f8bc101f0c223bce26218d2dc65135e5d62fbd79d48cac6fc38db287`.

From G9 with the local evaluator:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
D=autoresearch/temp8/dotty_1/astra63_support39
M=autoresearch.temp8.dotty_1.astra63_support39.elbow
python -m "$M" "$D/trial" --verify  # check archived algebra, geometry, entry cover
python -m "$M" "$D/replay"
python -m autoresearch.temp8.dotty_1.target318.witness_audit "$D/replay"
python -m "$M" "$D/replay" --verify
```

Source and output parser results, selector values, original label mapping and gauge clearance are in trial/receipt.json. Independent saved-byte audit in trial/four_route_audit.json. The material criterion is not met; the arm is parked.

