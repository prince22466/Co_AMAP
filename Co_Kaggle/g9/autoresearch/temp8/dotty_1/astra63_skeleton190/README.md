# n190 | Independent two-dimensional occupancy skeleton

**No score offer.** The cold mixed design returned 174, the greedy comparator 167, and the blind planted calibration 177. More importantly, a universal weighted-point argument excludes **190 beneath side 14 at any positions and any mixture of exactly 0°, ±atan(3/4), 45° modulo 90°**. It is not a bound for unrestricted angles. No scorer-side approximation, release of unpaid positions, or fit after failing the gate.

## 1. Portable all-center obstruction

Let any finite layout at side strictly below 14 be centered in the open square (−7,7)². Multiply world coordinates by five. Use two point grids: integer pairs i,j in [−34,34]², and half pairs i+½,j+½ with i,j from −35 to 34. Assign a nonnegative integer weight to each point. Equivalently move the whole layout by one arbitrarily small common translation so that no marker lies on a square edge and no transformed center is at a rounding tie. Strict side <14 provides the necessary margin. Thus assigned marker interiors of distinct units never overlap. All coordinates and membership statements below are in the scaled plane.

For a normal pair (c,d),(−d,c) define U=c x+d y and V=c y−d x. Let a,b be the nearest integers to the transformed center. The integer markers with |U−a|,|V−b|≤h lie strictly within the unit: the actual projected half-widths are 2.5 for axial, 12.5 for rational, and 5√2/2 > 3.5 for diamond. The nearest-center error is less than ½.

| Class | (c,d) | h | Necessary center window: max(|ca−db|,|da+cb|)≤ | Enumerated |
|---|---|---:|---:|---:|
| upright | (1,0) | 2 | 32 | 4,225 |
| positive rational | (4,3) | 12 | 791 | 100,237 |
| negative rational | (4,−3) | 12 | 791 | 100,237 |
| diamond | (1,1) | 3 | 63 | 8,065 |

Derivation of windows: the center satisfies |x|,|y| < 35 minus 5 times the world half extent (.5, .7, or 1/√2 respectively). Invert U,V and allow error (|c|+|d|)/2 in the unnormalized numerator. The corresponding bounds are <33, <791 (we include equality), and <63.93. All |a| and |b| are ≤241; even the rational case has |a|,|b| ≤ 7·791/25. A guaranteed interior marker outside the enumerated marker square would already contradict the outer wall.

On the half grid, both U,V are half-integers for upright and rational. Choose the respective nearest half-integer to each transformed center: a±½ and b±½. Each choice uses the same h. Taking the smallest total cost over the four combinations safely relaxes any coupling. For the diamond, both projections are still integers, so its original a,b work unchanged. The secondary grid compensates low-occupancy 24-point diamond masks. An exact computation is joint in x and y; these are not line-profile or angle-frequency tests.

The arrays in `weights.json` contain 630 nonnegative integer base weights (triangular index max(|i|,|j|)·(max+1)/2+min) and 35 weights of nested, centered, even-side half-grid squares. A point at half-grid max norm k+½ gets the sum from index k onward. Symmetry was used to discover prices, **not** to restrict packings. The checker `cover.py` expands both grids, projects every weighted point to doubled integer coordinates, and sums the resulting rectangular masks by prefix tables. It does not use any optimization, pose bank, floating sine, D4 reduction or training coset list for verification. The supplied `--discover` option uses a compressed LP only to propose the price vector.

Every one of 212,764 full transformed address classes costs at least **10,000,003**, whereas the entire grid costs **1,898,044,843**, less than 190×10,000,003. Consequently the count is ≤189 at all four bearings together, without specifying centers, contact ordering or connectivity. The numerical 189.804… is not a physical count and 189 is not claimed to be achievable.

**Transfer to a different shape.** If k units use other bearings, the sum of their strictly interior marker weights in any 190-layout must be at most **10,000,003 k − 1,955,727**. In particular one exception would have to cost ≤8,044,276. For given poses count strictly interior markers, not tangencies; a small enough common translation preserves those strict hits. Saving enough weight is necessary, not sufficient.

## 2. Blind positive calibration and mixed design

No donor or target CSV is loaded. At each width form the following whole-unit address layers, using a centered box of nominal width C.

* 1,521 upright alternatives: x=i+s(C−13)/2 and y=j+t(C−13)/2, i,j=−6…6 and s,t∈{−1,0,1} chosen independently. The 9 global phase layers each have 169 slots. The treatment can also put each row and column split at a different rank.
* 7,938 rational alternatives at (i/5,j/5), i,j=−31…31, with orientation σ atan(3/4), σ=±1. Each hand has 25 layers indexed by (4i+3σj) mod 25. Two different sites sharing that residue have integer relative displacement along **both** local axes (the second linear form is a multiple of the first modulo 25); each layer is internally compatible.
* 145 diamond alternatives at (i/√2,j/√2), i,j=−8…8, i+j even.

The 9,604 vertices have 1,118,434 strict physical conflict edges at both widths. Compile actual SAT masks for all near neighbors (farther than √2 cannot overlap); verify each layer has no internal conflicts. **Blind first:** the 169 outward-split axial slots are offered against all 145 diamonds. No target count, chosen diamond subset or desired release set is passed to the selector. The planted benchmark is 128 upright + 49 diamond. It recovers exactly 177 by removing 41 uprights and accepting 49 diamonds. This is calibration, not an n190 start.

For the mixed test, impose a signed handoff at (a−.4,b−.4) and (a+.4,b+.4) with opposite rational hands. Its real (.8,.8) step gives support separation 1.12 = .5+.5(.28+.96); both pieces avoid the central integer marker intersections. Use eight off-center integer pivots and both sign orders. The 169 initial upright candidates follow coupled staircase cuts: in row j the x split is x0 + [j≥1] − [j<0], and in column i the y split is y0 − [i≥1] + [i<0], with x0=(a+b) mod 2, y0=(a−b+1) mod 2. Opposing monotone split directions avoid diagonal collisions. Remove every incompatible old slot before counting the two anchors.

The exchange and the greedy control see exactly the same anchors, surviving start and 61 offers: diamonds, all 50 rational residue layers with the anchor registers first, nine upright layers and diamonds once more. At each exchange, old and incoming are individually independent sets. Their bipartite conflict matching identifies groups of old seats whose joint displacement frees a greater number of new ones. Alternating reachability yields a compatible subset whose cardinality is the number of distinct vertices minus the matching size, hence maximum **for that single offer**. Retain the old arrangement on ties where possible. No local winning step is claimed globally optimal. The decoy greedily accepts only individually free incoming seats.

## 3. Result and hard charges

| Nominal C | Measured side, representative controls | Blind | Mixed best / median | Greedy best / median | Paired wins |
|---|---:|---:|---:|---:|---:|
| 13.999994 | 13.999996599998797 | 177 | 174 / 174 | 167 / 166.5 | 16/16 |
| 13.991994 | 13.991996598398798 | 177 | 174 / 174 | 167 / 166.5 | 16/16 |

Top endpoints are selected first by count, then rational population. The representative mixed handoff (−3,2,−1) starts with 164 **after** charging the two incoming signs and all displaced supports. Its two productive moves remove 45 and admit 54, then remove 4 and admit 5. Final inventory is 114 upright, 6 negative rational, 1 positive rational, 53 diamond. Two outer bands can be sliced off; an actual **148-unit** interior subset (88 upright and all tilted pieces) permits no horizontal or vertical through-cut. Both projected interval unions remain strictly connected, with successive overlaps at least .104003 and .367964 at the material width. This certifies a non-guillotine core, not a fully inseparable exterior.

A separate integer certificate covers the **entire finite menu**, not just the exchange path. `finite.py` uses the 0.1-grid and strict interior incidence with weights from `finite_weights.json`. For axial sites at C∈[13.991994,14), the arm shifts in tenths are in [4.95997,5), with constant integer membership, so a representative 4.5 gives the same set. For the rational projections the integer half-width is 25 with strict inequality. For diamonds round the irrational bounds (i±j±1)√50 using integer square root. Every slot costs ≥10,000,000 and all points together cost 1,840,725,995, giving ≤184. Hence the generator is at least six short even with ideal reordering; the actual mixed result is 16 short. The stronger-scope four-bearing bound in §1 separately rules out 190 even if all centers are freed.

All 66 endpoints (2 blind + 64 mixed/control) pass full SAT and wall checks, followed by center-only padding 1.0000002 plus a .000001 inset in lower-left coordinates, then the pinned decimal, Python, pandas default and pandas round-trip v20 paths. The actual side is in each receipt, not the rounded CSV filename. Each case saves representative controls and `all_endpoints.json.gz` with IDs, accepted/released counts, wall, pair, hash and parser evidence for every endpoint. No 189 precursor or credible free unit, and no further fitting.

## Replay

From Co_Kaggle/g9:

```sh
python -B -m autoresearch.temp8.dotty_1.astra63_skeleton190.cover     # integer all-center proof alone
python -B -m autoresearch.temp8.dotty_1.astra63_skeleton190.finite    # integer discrete proof alone
python -B -m autoresearch.temp8.dotty_1.astra63_skeleton190.run       # blind, matched tests, both certificates
```

The main run uses one CPU thread and about 8 CPU seconds. To regenerate LP price proposals rather than simply verify them, use `--discover` on either certificate module in a scratch copy; discovery may depend on the LP solver version. Verification needs only the supplied integers.

