# Why two grain islands plus axis-aligned exterior cannot reach 91 here

**No score offer.** In a fixed 9.999 square, the best constructed profile held 72 unit squares. S13 already packs 90 in 9.99403876658 (see verified.json for the exact value); n91 itself falls back to 10. Every constructed count here was also compared with its **own** S13 layout.

**Construction.** Generate uneven, off-center reaches for two genuinely different tilted grids (45° and −atan(1/2), or atan(1/2) and −45°). In their overlapping reaches, prioritize a complete row of one grain; reverse priority in the paired branch. Grow four-neighbor connected teeth around it, avoiding grid cells that bury two exterior witness points. Retain the largest high-credit connected component of the other grain compatible with the actual retained tiles. No straight dividing seam or rectangular bounding separation is imposed. These are finitely many fixed grain shapes, not a search over every possible bearing and polyomino. A row is protected on its own grid; this is not a literal transfer of the same tile coordinates between incompatible bearings.

For each fixed pair, each horizontal and vertical wall lane is cut into intervals by the actual Minkowski exclusion of a unit axis square around *each tilted tile*. Dense trains are placed independently in every remaining interval. Each parallel collection is internally legal; combining a horizontal and a vertical collection is a bipartite conflict problem, solved by maximum matching. The small side-4.75 control gains a genuine tile: 13 tiles from the best horizontal arm or 13 from the best vertical arm, **14** from mixing them. No achieved count here beats S13.

**Cheap gate vs physical gate.** At side 9.999 the 9 interior marks on each axis are spaced 0.9999; the endpoint distances are also <1. Every axis-aligned unit square strictly contains one of the resulting 81 points. Distinct unit squares cannot claim the same interior point. For M fixed grain tiles burying b points, 81 + M − b is an upper, not a construction. Of 2,676 generated row/priority/phase allocations (not necessarily geometrically unique), **137** pass 91 under this cheap gate, best 92.

The stronger gate asks whether each grid point could actually be inside any legal axis-aligned exterior square. Discretize the *possible centers* into closed 0.04 cells covering the full allowable center square. Using integer SAT projections against shrunken, exactly axis-diagonal or rational-slope fixed-tile proxies, eliminate a cell only when every center in it causes interior overlap. Micron rounding of each archived grain center and tiny bearing serialization error are covered by the proxy inset. An exterior site is unavailable if no remaining cell intersects its unit-wide possible-center box; testing all sites gives a valid upper over **arbitrary continuous positions of every exterior unit square**, not only the constructed lanes. Across all generated layouts this upper is at most **82**; among the 137 initial passers it is at most **78**. Any n91 packing retaining one of these profiles therefore needs at least **nine further nonaxis tiles**. This does not exclude other island poses/shapes or a mixed-bearing exterior.

**Where the four real constructions stopped.** The top four initially qualifying phase allocations were fitted, not all 137. Refining the integer center cells to 0.02 and assigning each hypothetical axis square a distinct reachable site tightens the upper. A center domain is discarded if it forces a second assigned witness point inside that square. Necessary pairwise separation of two axis-aligned unit squares is at least one along x or y. When necessary, enumerate all choices of a single unassigned reachable site; pruning only uses necessary conditions. The hard upper then equals the verified construction in every case:

| Profile | Fixed grain tiles | Best H-only / V-only | Mixed construction | Any axis exterior, proven maximum total |
|---|---:|---:|---:|---:|
| A | 54 | 68 / 70 | 72 | 72 |
| B | 54 | 68 / 69 | 70 | 70 |
| C | 53 | 68 / 69 | 70 | 70 |
| D | 52 | 70 / 71 | 71 | 71 |

No better exterior lane phasing can rescue these four geometries. The simple buried-point count rewards tiles with inaccessible narrow voids; the expensive exterior placement is not the bottleneck. Use the reachable-site test *before* selecting similar grains.

**Replay (scratch copy).** Set PYTHONPATH to the existing project's local_replay, seam, analytic, interlace, lattice and growth utility directories plus OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1. Run:
1. `python weave.py toy && python weave.py scan` for the two-grain generator, lane control and four constructions.
2. `REACH_CELL=40000 python reachable.py` for the all-profile integer upper (micron grid units).
3. `REACH_CELL=20000 python saturation.py` for the four tight maxima.
4. `python validate.py path/to/s13.csv` for exact and two alternate v20 parses plus comparison against the digest-pinned incumbent. Frozen results are in verified.json, reachable.json, and saturation.json.

Independent replay used `REACH_CELL=20000 python saturation.py` for the four tight caps and `REACH_CELL=40000 python reachable.py` for the family preflight. The coarser 0.04 pass alone gives 71 on profile 2; the 0.02 refinement establishes 70.
