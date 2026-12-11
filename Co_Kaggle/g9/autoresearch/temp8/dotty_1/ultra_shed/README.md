# Selective shedding and continuous marker routes at n=344/384

**No score offer.** This experiment allows a nonrectangular retained subset of a rationally oriented tilted lattice. All axis tiles are modeled at arbitrary continuous locations in the necessary upper bound; separate strict witnesses are genuine packings, not relaxed occupancy counts. No external packing coordinates and no global nonlinear fits.

## Marker/router upper bound

Fix the box and a tilted lattice phase, keep any subset of lattice tiles, and place all other tiles axis-aligned. Choose k=floor(L) unit-spaced markers per direction in the box. Under a generic marker phase every axis tile contains one distinct marker. If a selected marker translation is nongeneric, take a sequence of generic shifts converging to it; a constant subsequence of the finite assignments gives distinct markers in closed cells. Thus each axis tile center must lie in an associated marker's closed unit cell, clipped by the box wall constraints.

An axis tile overlaps a fixed tilted tile exactly inside its configuration-space Minkowski polygon. Subdivide each marker cell by the supporting lines of every relevant tilted obstacle. If an axis center can avoid certain retained tilted tiles, the closure of its arrangement face contains a vertex that avoids those tiles as well (touching legal). Enumerate these vertices and retain each marker's inclusion-minimal blocker sets. A binary model chooses at most one axis route per marker, and each blocker chosen by a route must be shed from the tilted lattice. This upper model does not require the tilted subset to be connected, so it remains valid for any connected subset. It also initially ignores axis-axis collisions and therefore can overstate achievable count. Model uses double-precision outward/overlap guards, not rational interval certification.

Strict lower witnesses use compatible whole squares at checked vertices, basin centroids and other marker sites. No upper occupancy is reported as a legal witness.

## Continuous pair and chain cuts

If a small specified group of tilted obstacles is retained, compute the exact extrema of all admissible axis centers in a marker cell from its arrangement vertices after excluding those obstacles. A neighbor-axis marker pair may have *no* simultaneously legal axis centers under their selected tilted conditions, even when both were separately viable. Add a conditioned binary conflict cut. These extrema only need an AABB: for an axis pair, if neither axis can reach center separation 1, every possible pair overlaps.

An even stronger obstruction accumulates along a sequence of adjacent marker cells. Their longitudinal order is fixed by the closed marker cells. If their lateral supports cannot separate them, each selected adjacent pair must separate by at least 1 in the longitudinal direction. Thus the first lower center bound plus the number of links may exceed the final upper center bound even if every pair can separately fit. The three-marker control explicitly has legal adjacent pairs but no feasible three-marker chain. Each discovered cut stores the active marker IDs and a minimized subset of retained tilted tiles that suffice to force the conflict.

## Results and scope

| Box / precursors | Complete router | Stronger finite bound | Interpretation |
|---|---:|---:|---|
|n344, L=18.9906, tanθ=1/3, lattice phase (.50,.10)|344|**343**|18 added chain cuts; exact MILP closes, ruling out 344 for this tilted lattice and arbitrary axis placements (guarded geometry).|
|n344, L=18.9906, tanθ=1/2, centered|349|345|3,474 conditional neighbor cuts; unresolved at target.|
|n384, L=19.988, tanθ=1/2, centered|387|**383**|3,768 conditional neighbor cuts; exact MILP closes, ruling out 384 for this tilted lattice.|
|n384, L=19.988, tanθ=1/3, lattice phase (.50,.10)|385|385|45 added chain cuts; unresolved.|
|n384, L=19.988, tanθ=3/4, lattice phase (.31,.17)|**361**|not needed|The router alone excludes 384 for this tilted lattice.|

At n344 the largest cut stemmed from 12 selected axis markers and only two retained tilted squares (lattice bank indices 252 and 307) that force a vertical shortfall ~0.96945. This is a geometric reason an apparently sufficient 344-item binary relaxation cannot be realized in the box. Results do not constrain other phases, angles, arbitrary tilted positions, multiple independent tilted lattices, or larger boxes. In particular 18.9906 is a guarded target below S13 n344's 18.9907340344, not a proof over that entire remaining interval.

Across 16 initial finite models, best constructive counts 316/344 (verified actual width 18.8598070, S13 n316 uses side 18) and 365/384 (verified actual width 19.8905891, S13 n365 uses side 19.5995355). Both are worse. The independent analytic central diagonal control proves all five tiles at 2.7071088095; a constructed connected L-triomino plus separate axis tile also verifies. All actual fixtures and witnesses pass the pinned local Kaggle v20 checker via text-preserved coordinates, Python float strings and default pandas parse-and-save.

## Replay

From `Co_Kaggle/g9`:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
M=autoresearch.temp8.dotty_1.ultra_shed
python -m "$M.router" --out replay_shed_probe --seconds 2.8
python -m "$M.neighbors" --out replay_shed_neighbors.json
python -m "$M.chains" --out replay_shed_chains
```

Receipts: `probe/receipt.json`, `neighbors.json`, `chain_cuts/344.json`, `chain_cuts/384.json`. Decision budgets are fixed; the one loose 45° neighbor run timed out with incumbent 354 and dual 356 (not an exact optimum). No file is a Kaggle submission.

