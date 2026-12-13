# n107: the mirrored end and the shared return corridor

**The frozen 103-seat exchange tops out at 105.** Freeing both neighboring paired rungs too leaves 99 held; it still cannot take the eight unrestricted units needed for 107. Its physical count is between 105 and 106, not a proven 106. This is a geometric bound on two guarded subfamilies, not a claim about all n107 packings.

Run from the G9 directory: `python -B autoresearch/temp8/dotty_1/astra63_returnbound107/replay.py /tmp/local107` (single CPU thread, ~8 process seconds, Python with the local v20 dependencies and g++/libstdc++ C++17). SHA-256 of proof.json: `27dde063dda0ffa642bf011702082b1aba926abac4b50ecdc3552200064af85a`. The output contains source/input hashes, deterministic graph traces and physical checks. No fitting, external coordinates, score proposal, upload or upstream change.

## Scope and accounting

Use original zero-based n106 labels from the pinned S13 CSV. Put each raw center at (x+L/2,y+L/2), L=10.822908044132856. Add C−L to the y of #0..35 and x of #36..80, C=10.841661. Remove the upper seven #81,84,85,102..105. Add the eight images of #82,83,86..91 under (x,y,a)→(C−y,C−x,−a), keeping the originals too. Here these images are scratch IDs 106..113 **after removing the old seven**. Their IDs in the sibling 107-universe are respectively 81,84,85,102..105,106. No label is counted twice.

* Base: free #20,77,100,101. That leaves 106−7+8−4=103 paid and requires four genuine returns, anywhere, at any independent angles.
* One alternate: also free #98,99 and the images of #90,91 (scratch 112,113). That leaves 99 paid and requires eight returns. The test allows complete reassignment across both sides, not just local replacements in the vacated slots.

All held centers can move independently by ±.005 in each world coordinate and their angles by ±.005 radians modulo π/2. Every other square is unrestricted. The wall domain is [0,10.841670]², a relaxation of the target 10.8416671928435. The register is in this frame, not silently rescaled with width. No need for exact reflections of the perturbed poses. Larger changes to retained seats, another end grain, or other register choices are not excluded.

## Results

| held | covering cells | left relaxed max | right relaxed max | joint relaxed max | paid physical | upper total |
|---:|---:|---:|---:|---:|---:|---:|
|103|1,836|1|1|2|103+1+1=105|105|
|99|3,431|4|4|7|99+3+3=105|106|

The main 103 proof can be read directly from the center enclosures. Every free center lies in one of these two boxes, after all walls and held obstructions across the **whole domain**, not just the anticipated elbow:

* [5.493908,5.556250] × [8.281250,8.348177], squared diameter .008365748293;
* [7.381250,8.350496] × [6.481250,6.675000], squared diameter .976976871016.

Each squared diameter is <1, so at most one unit can fit there (their inscribed disks have radius .5). Both are actually occupied by the paid witness. The broad alternate cannot be treated as detached: at x=6.66 the two sides each support a **relaxed** four-clique in isolation, but 542,359 of 2,938,384 possible cross edges are missing, and no eight-clique exists. The combined test visits 1,233,392 search prefixes. The x=6.66 cut is a root-cell boundary; no covering cell straddles it. Points exactly on the cut may be assigned once to a covering side. A physical 106 would need a true 4+3; independent cell cliques alone do not witness either the four or such a joint placement. The actual 105 occupies both sides 3+3.

## Why this is an upper bound

1. **Angular coverage.** For a square rotated by at most d from a chosen orientation, a concentric square at the chosen orientation of side 1/(cos d+sin d) is contained in it. The held proxy uses d=.005, keeping the actual shifted center. For any free square, 64 periodic angular intervals cover every orientation modulo π/2, using d=π/256. Bins cover ±π/4 including wraparound. We do not snap the real unit to a discrete angle or center.
2. **Outward arithmetic.** geometry.py uses integer intervals at scale 10^24. Machin’s identity provides the π/2 bracket; sine/cosine Taylor bounds through degree 25 on [−1,1] include a 10^−24 error bound. Pair support for half-widths a,b on either axis of the first square is a+b(|cos Δ|+|sin Δ|); switch a,b on the other square’s axes. Thresholds round down to microunits and are weakened by 32 more. Each fixed normal component and held center component has error <1 microunit. At relative components <11, projected normal error is <22 microunits; a held center contributes <2 more, and flooring a projected maximum loses <1. The 32 allowance covers these. Wall support rounds down with two extra microunits. Integer dot products and squared distances use int64. Disk contraction uses a square-root estimate only after checking that its square is no greater than the exact radicand. The guard on the held center for that step has an additional two microunits.
3. **Cover, not samples.** All centers lie in [.5,W−.5]². Start with a grid of closed cells of width 4h, clipping the last row/column outward to the wall domain. Here h=.00625 (103 held) or .035 (99). Clip an interval only by necessary disk separation: if the largest possible difference on one coordinate is d<1, the other needs at least floor(sqrt(1−d²)) in lattice units. If both possible orders work, do not contract. For each angular bin, reject the box only if a wall cannot be cleared or some obstacle fails all four guarded separating-axis tests throughout. The absolute projection upper at a cell uses its midpoint plus full projected half-widths, including independent held translations. Split surviving boxes to max side h. Every surviving cell has diameter <1, so two real free units must occupy distinct cells.
4. **Necessary pair edges.** On copies of each pair of cells, repeat disk clipping. Keeping an untested pair as an edge is always safe. Otherwise require some angular bin on each that could satisfy at least one of the four separation tests. For equal free proxies, required offset increases with angular bin distance from 0 to π/4. The table is checked monotone, so circular bit masks enumerate all possible partner bins. Pair maxima need not be simultaneously attainable. Ignoring this and consistency of held motions only enlarges the graph.
5. **Exact finite exclusion.** A real collection of k free squares induces a k-clique. The C++ recursion greedily colors candidate vertices into independent classes and processes prefixes in reverse color order. A prefix using c colors cannot supply more than c clique members. For each remaining choice, recurse only on earlier neighbors, exhausting every clique unless the proper-color or cardinality bound closes it. The replay verifies witness node IDs for the claimed relaxed maxima and excludes one higher for both halves and for the union. There is no solver-status inference or proof from a timed-out limit. In the trace, relaxed = side, node count, clique size and node IDs; excluded = side, size ruled out, prefix count, histogram by depth; side 2 denotes the union.

## Paid controls and stopping rule

The sibling's astra63_return107 open103 and paired 105 are checked again by one-to-one interval matching against all 103 guarded roles (max component error 4.103e−6), interval SAT on 5,253/5,460 pairs, all four walls, and decimal/Python-float/pandas-default/pandas-round-trip v20 paths. Both occupancies have side ≤10.8416639524983, minimum raw SAT gap >2.99e−7 and minimum wall slack ≥1.15e−6. The CSV row indices of the actual 105 extras are [103] and [104] for the main case, and [96,97,103] and [101,102,104] in the alternate.

Any 107 along this route must also break at least one of the 99 guarded retained registrations, not merely rearrange the eight free units or recut the throat between the two mirrored rungs. No more search within that chart is warranted.

