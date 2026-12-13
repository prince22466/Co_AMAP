# Commensurate two-bearing repeating ladders and an independent charged bridge

**No score offer.** Predeclared targets n90 under 9.993 (S13 n90 side 9.9940387666) and n384 under 19.988 (S13 grid side 20). No global nonlinear fit, archive poses, or Kaggle upload.

## Periodic construction and counting

Let p,q be primitive integers and D=p²+q². A tilted unit lattice has centers `((qi−pj)/√D, (pi+qj)/√D)` for integer i,j. At each integer vertical level V=pi+qj, there is exactly one horizontal residue U=qi−pj mod D, since `U ≡ (q p⁻¹ mod D) V (mod D)`. Thus each vertical level repeats at horizontal period √D. Distinct representations of the same D, e.g. (1,8) and (4,7) for 65, yield two unlike bearings with the **same repeat period**. Neither bank is imported. The two bands can interdigitate across a predeclared seam collar; neither is cut off at a rigid dividing line.

For every pair of levels, restrict the four separating-axis conditions to the relative horizontal displacement at that level's fixed vertical difference. Intersection gives the forbidden longitudinal phase interval, modulo the common period. Lattice copies inside the finite box are integer period translates, so their weights change only at wall events. Sweep collision endpoints, weight endpoints and intervening open-interval midpoints. At each phase, maximum weighted independent set on the bipartite graph selects entire levels, computed by minimum vertex cover via max flow. Optionally require the level conflict to be realized by at least one pair of copies in the actual finite window instead of everywhere on the cylinder. Note this optimizes unconstrained weights per selected phase; the retained sampled solutions additionally contain at least two tiles of each bearing, without asserting a completeness proof with that minimum-bearing filter.

The tested vertical policies and two absolute anchor choices give 72 scored combinations and **200,432** event probes. Finite-window edges changed the best core count in just one matched model. A separate exact axis cap refill (outside actual occupied square polygons) was tested on the best 16 scaffolds per size, not exhaustively across every phase/model.

| Size target | Best strict ladder count | Best legal with boundary cap (exact side) |
|---|---:|---|
|90|76|77 at 9.915157790263564|
|384|349|349 at 19.972438279359615|

The smaller n77 and n349 witnesses also lose to their S13 widths (9 and 19). Both made it through the pinned exact v20 decimal checker on text-preserved coordinates, Python float strings, and default pandas parse-and-save.

## Independent five-/ten-square motif at the seam

Generate a five-square quincunx from first principles; the ten-square counterpart adds an analytic one-layer axis frame. This replaces a conventional axis patch with a local diagonal defect (the small analytic reference gains 1 over the axis capacity). For each top scaffold, bridge bearing and seam height, sweep every horizontal bridge collision event relative to the available complete residue levels. If any tile in a level obstructs a bridge tile, discard that level and **reselect the best compatible levels from the full remaining banks**, not just the old accepted tiles. Accounting includes the entire independent bridge. This is a finite collection of vertical/angle choices, but continuous horizontal event enumeration within each.

56 bridge models and 56,690 longitudinal events. Every bridge lost strict total count versus its matched unchanged backbone: least loss two tiles at n90 and four at n384. The best exact axis-cap completions are **75** and **344**, respectively (versus **77** and **349** without a bridge). No payoff from forcing these locally efficient motifs into the globally periodic seam.

## Bound over both longitudinal phases

This rejects a broader family than the two anchor choices. At fixed vertical levels, each individual bank's maximum crop count over all absolute horizontal phases is known by its wall events. For every relative phase, every eligible level has at least floor((available horizontal span)/√D) copies (with a conservative guard). To select compatible rows on the cylinder, one must drop a vertex cover of the forced cross-level collisions, so a weighted cover with those minimum per-level copy counts lower-bounds the loss. Minimize that forced cover over **every** guarded relative-contact event and open interval. Subtract the minimum unavoidable loss from the sum of the independent maximum crop counts.

For the finite window, only subtract a collision if it inevitably has a copy pair inside both walls at every common absolute phase. This holds when the intersection of the first center's wall interval and its version translated by the neighbor displacement contains a complete period. Both computations deliberately shrink collision intervals and loosen width bounds. They are guarded floating-point calculations with mathematical event structure, not interval arithmetic.

Result: at n384, **all 40** fixed vertical/family/mode combinations are ruled out for the two-ladder core alone at the tested width, across both continuous horizontal phases (largest cap **367**). At n90 the same procedure closes **14/32** combinations below 90; remaining caps are inconclusive. The bound does **not** constrain added bridge/cap motifs, arbitrary vertical phase policies, or other packings.

## Positive controls and replay

- 72 weighted-flow cases agree with brute-force subsets.
- Explicit two-bearing common-period contact event changes exact count **1→2**; both selected unit squares certify at width 2.6903473458920844.
- The analytic five-square tilted-pocket/cap and independently templated five-/ten-square bridge packets all pass the three pinned verifier routes.
- Final best n90 witness SHA256 `85b17b3c9ab7a28ef107bca6c67455bb96edcc4cb4afd1ad0de24a519e2a1a30`; n384 `979245aacc5d38591f3ba0554662c5ba3f800adbdc6f130732b3427486625bce`.

From `Co_Kaggle/g9`:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m autoresearch.temp8.dotty_1.ultra_ladder.commensurate --out ladder_run/probe --vertical 4 --baseline submissions/submission_13.csv
python -m autoresearch.temp8.dotty_1.ultra_ladder.bridge --out ladder_run/bridge
python -m autoresearch.temp8.dotty_1.ultra_ladder.all_phases --out ladder_run/phase_caps.json --ladder-receipt ladder_run/probe/receipt.json
```

Checked-in compact receipts reproduce the full numerical records without indentation. All CSVs are research fixtures, not a competition submission.
