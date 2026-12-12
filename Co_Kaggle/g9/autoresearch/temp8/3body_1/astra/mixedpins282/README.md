# n282: nine tilted squares pass the marker test but prevent the upright refill

**The exact 121 + 9 partial admits at most 134 more exactly upright units, so its total is at most 264, not 282.** In the width-16.980 box, nine explicit full-size tilted unit squares avoid the 121-square S6 n273 grain and all continuously shifted inspection points. The other 152 upright units were not placed or searched for. The scanline proof below rules out that requested number for these fixed poses. This preflight does not produce a competition score.

**Source.** The n273 block in submission_6.csv is translated *once* to center the midpoint of the full donor bounds in the 16.980 square. Its original 152 upright tiles are then absent from the partial witness; its 121 tilted units never move. We do not read n282 coordinates or use any other donor. Raw file SHA and numeric checks are in receipt.json.

## Why the same fixed grain blocks a whole phase window

In any generic shifted unit lattice, an upright unit square contains exactly one point strictly in its interior. With phase in (.98,1)², there are exactly 16×16 = 256 points inside the open target box. The two distinct phases (.98515625,.98890625) and (.9909,.9945), a distance >.008 apart, have the same 104 distinct lattice indices strictly inside the same 104 distinct grain owners, with depth respectively >.030059789 and >.030060555. Thus if 152 exterior units are upright, all 152 other points are needed, and no exterior tilted tile can contain a further lattice point strictly inside. Boundary touches cannot by themselves be excluded.

The four extreme phases (.98,.98), (.98,1), (1,.98), (1,1) retain that correspondence with minimum depth >.017021530. Convexity, or the affine inequalities for each inset square, extends it to every intermediate phase. The extrema are used for coverage interpolation only; the precise 16×16 *generic count* applies to the open phase box. Hence the strict interior of any exterior tilted unit must be disjoint from all 256 **open inspection cells** (i+.98,i+1)×(j+.98,j+1), i,j=0,…,15. If it contains such a marker, a small generic phase perturbation preserves it and all protected owners while avoiding all upright edges. The witness below in fact clears every *closed* inspection cell, a stronger positive check. No stronger exclusion at boundary-only contact is assumed.

**Motion scope:** .017021530 is not a .03 Hausdorff-motion guarantee. A distinct, smaller closed phase square [.985768,.989114] × [.988658,.992004] with width .003346 keeps all protected points >.030006983 deep; this restricted test survives ≤.03 Hausdorff motion of the same convex owners. It is not assumed that the original whole-window result survives such motion.

**Threshold on allowed tilts.** For a square of folded angle θ∈[0,π/4], its concentric upright inscribed square has side 1/(cos θ + sin θ). For an open lattice phase square of width w, every point of the plane lies within L∞ distance *arbitrarily close to at most* (1−w)/2 from a possible grid marker: wrap its coordinates modulo 1 and use the nearest open phase interval in each coordinate. If the inscribed square has side strictly greater than 1−w, an interior marker is forced. Since a square must lie inside the large box, any strictly interior marker so obtained lies in that box. Thus cos θ + sin θ ≥ 1/(1−w) is necessary; equality is not excluded. The slope is strictly positive in this angular range below π/4. Interval comparison brackets the necessary threshold at 1.1815682°–1.1815683° for fully fixed w=.02, and .1926796°–.1926797° for the robust subwindow. This is not sufficient for geometric compatibility.

## The nine-square witness

Every center is (i+.49,j+.49), every bearing −.3 radians, side exactly one. The integer pairs are (2,6), (3,5), (4,4), (4,12), (6,14), (10,2), (12,4), (12,12), (14,10). With 55-decimal interval arithmetic, direct four-axis SAT checks certify minimum separating projection ≥.043782700 to the grain over 1,089 pairs, ≥.250856695 for the 36 new/new pairs, ≥.112919780 for the 2,304 new/closed-inspection-cell pairs, and ≥1.864571652 to the box walls. Each new tile has a grain neighbor with SAT gap <.13; these are genuinely near-grain sites. The numeric values are projection gaps, not assertions about maximum achievable packing.

Reproduce from g9-temp8, with Python and mpmath available:

    h=research_astra_solver/mixedpins282
    PYTHONDONTWRITEBYTECODE=1 python "$h/replay.py" s6.csv | cmp - "$h/receipt.json"

## Why the remaining 152 upright units cannot fit around **these** nine

The 256-point inspection constraint is necessary but insufficient. For a second, independent necessary test, keep the same 121 grain poses and the same nine new poses fixed. Draw 16 horizontal lines y = .990 + j, j=0,…,15. Because they repeat every unit, a generic shift crosses every hypothetical upright unit in exactly one horizontal chord of length one. This statement remains true for upright units touching the outer walls. In the 16 lines there are only 271.68 total units of length; the convex fixed squares already intercept **at least 125.0454505891**. Thus 146.6345494109 or less remains, allowing at most **146** upright units. Flooring each line individually gives at most **139**. Stronger: one unit chord cannot span a fixed occupied interval of positive length. Floor each connected free interval individually, then sum over the 16 lines: at most **134**. This last number is an upper, not a constructed 134-unit refill.

**Proof guards:** Each fixed tilted unit is the intersection of its two exact material-axis strips. Solve their inequalities on a scanline, clip to [0,16.980], use outward interval arithmetic over a transverse phase neighborhood of ±0.00000001, then *round the occupied interval inward* onto a 1e−10 grid. The union of these conservative cores is certainly occupied at every phase in the neighborhood. Their complement is an **outer** enclosure of the free space. A free interval of length exactly one allows one upright chord in the count, so a boundary touch is not discarded. An arbitrarily small generic phase perturbation avoids every horizontal edge of the hypothetical upright units while preserving all fixed cores. No assumption about an unknown upright assembly is needed. Vertical checks interchange the axes. All six registered H/V phases give 134 as this component upper; they are not six independent sources. Positive control: the same H/V phase .990, applied to the unchanged 121-tile grain without the nine, gives an upper of exactly **152** in each direction, compatible with the 152 upright units the source already contains.

This does **not** exclude a different selection or positioning of nine, more tilted exterior squares, or changes to the grain. In particular the 264 ceiling is not a bound for unrestricted n282, the original n273 donor, nor all center-midpoint designs. No alternative was tried.

Residual replay, with per-line integer lengths and component floors:

    PYTHONDONTWRITEBYTECODE=1 python "$h/residual.py" s6.csv | cmp - "$h/residual.json"

Package: README.md, replay.py, receipt.json, residual.py, residual.json. No optimization, external shape data, or full submission. The first receipt includes every owner label, finite witness and phase-domain verification; the residual receipt includes all six complete sets of sixteen chord checks.
