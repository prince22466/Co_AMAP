# n201: designing the empty passing network before its complement

**No gain.** Target side 14.705; S13 already packs 200 at 14.65685424949 and 201 at 14.70710678119. The wall design fits 193 at 14.56618962865, but S13 fits **193 at 14**. The result is a tight capacity certificate for this passing-bay design, **not** an exclusion of n201.

## Inverse construction and matched test

We start from the vacant *motion space*, not a fixed backbone or donor. Six disjoint unit-square socket poses form a bent six-site footprint (3/2/1 teeth), under a common nonaxis bearing. Five labeled squares occupy the sockets, one is empty. The shared vacancy can move across two intersecting branches. The footprint forbidden to complementary material is the union of actual swept square polygons, not the enclosing rectangle, nor just six endpoint masks. For each straight translation this polygon is the convex hull of two endpoint squares. Dilating it by an upright unit square gives the forbidden positions for upright complement centers. Only after prescribing these paths do we choose all complement centers, independently interleaving horizontal and vertical rows by maximum bipartite matching. Each arm gets the same 81 paired row-phase/complement trials.

Matched split arm: same six socket poses, same initial five occupants, same complement generation rule and budget (new forbidden sweeps may alter which candidates survive), but remove the two connecting edges. To move label 0 from socket 0 to socket 4, the shared arm needs six unit slides (verified by breadth-first search); no label crosses the two components of the split arm. No claim that every possible token permutation is reachable. The extra edges cost no actual furniture count in these fixtures. An independent swept-SAT verifier checks all times against complement obstacles and nonmoving occupants, not just endpoint legality. Minimum positive clearance along the tested route exceeds 9.9e−7 to the complement and 1.99e−5 to fellow movable tiles.

| Fixture | Occupants + selected upright | Complement upper from buried sites | Total upper | Strict own-count comparison |
|---|---:|---:|---:|---|
| Toy, both arms | 5+9=14 | 16−7=9 | **14** | 4.64412512 vs S13 4 |
| Wall, both arms | 5+188=193 | 196−8=188 | **193** | 14.56618963 vs S13 14 |
| Interior, both arms | 5+188=193 | 196−7=189 | 194 | 14.66580719 vs S13 14 |

S13 and all six witness files are checked on their own counts. Every witness passed the original decimal, pandas round-trip and pandas default routes. A witness upper for the interior network is not necessarily attainable. No submissions or external layouts.

## General obstruction: why keeping this much usable space has a cost

Let the box side be L∈(m,m+1). Translate the *infinite* integer grid with each phase strictly between L−m and 1. Its intersection with the box is exactly m×m points: the preceding/next levels lie outside, and nothing placed in the box can bury an outside grid point. A generic small change of translation avoids the boundaries of all finitely many terminal and complement squares, avoids placing terminal centers on edges, and avoids grid-edge midpoints or grid vertices on any of the prescribed finite polygonal center paths (finite unions of line segments are null sets under translation). The phases lie in a nonempty open set, including near-wall cases. A site is bad if it is **strictly** inside one of the poses protected by the reservation, including all motions and all socket poses. Write B for the number of bad sites. An upright complementary square uses exactly one grid site, distinct from all the others and from all bad sites: at most m²−B upright complements.

Suppose M terminal socket poses are **mutually disjoint simultaneously**, even though only M−1 are normally used. Their centers lie in the same connected finite polygonal center network, every point of which supports a protected **unit square** (its bearing may change). Each good grid site therefore excludes *center* locations in its radius-½ open disk. Two adjacent good sites fence their separating length-one grid segment except its midpoint. By the generic choice above the network cannot cross this midpoint either. In the graph of grid cells, only edges incident to a bad endpoint can thus be crossed. One bad point can unite at most four incident cells; a connected component involving B bad points contains at most **1+3B** cells (add the size-four incident-cell hyperedges in connected order; each contributes at most three new cells).

At most B terminal squares can themselves contain a grid site: each such square contains at least one bad point, and distinct square interiors are disjoint. Any other terminal center is farther than or equal to ½ from all four grid corners of its containing cell because its square contains the radius-½ incircle. Rescale to an open unit cell: each corner’s excluded open disk includes the triangle cut off by the line through its neighboring edge midpoints. The remaining centers are in the **open** midpoint diamond: e.g. for x,y>0 with x+y≤½ one has x²+y²<(½)². This diamond has diameter one, so two such centers cannot lie in the same cell: nonoverlapping unit-square incircles require center distance ≥1. Thus

```
M − B ≤ 1 + 3 B,  or equivalently  B ≥ ceil((M−1)/4).
```

In particular B=0 supports at most one terminal, B=1 at most five. **Six** simultaneously compatible sockets in one connected network imply **at least two unusable sites**. For L=14.705, five occupants plus any upright complement therefore have total ≤196−2+5=**199**. Even one additional nonaxis complement is insufficient to reach 201 under this reservation: it contributes at most one extra tile to that count. At least two more nonaxis tiles or a different reservation are necessary, not sufficient. This argument does **not** apply if the sixth socket cannot coexist geometrically with the first five, the network is disconnected, paths prescribe motions only of sub-unit placeholders, or the remaining tiles are freely mixed. It does not claim optimal 201-packings require any motion at all. The bound is about the protected free space; complementary upright positions are otherwise arbitrary.

## Concrete certificates and replay

For each arm, retain one explicit grid phase and one local interpolation parameter t per bad point. `replay.py` solves the two local projected strip inequalities over t∈[0,1] with rational arithmetic using the saved decimal translations. Sine/cosine coefficient approximations have error below 2e−15 (11 alternating Taylor terms at |a|<1 rounded to 15 decimals). All coordinates are <16; the 1e−8 inward support guard dominates both projected errors. The identified points are strictly interior, allowing a generic nearby phase retaining that count. This gives the concrete upper independently of the finite placement or path search. `pins.json` preserves the interpolation witnesses. The topology bound itself does not rely on the numeric example.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=../../../local_replay
python replay.py ../../../s13.csv > /tmp/bays201.json
cmp /tmp/bays201.json receipt.json
```
