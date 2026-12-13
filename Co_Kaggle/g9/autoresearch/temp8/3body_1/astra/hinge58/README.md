# 58 squares: why the hinged staggered-domino construction stopped

**No score offer.** Submission 13 uses the official side-8 grid fallback for 58 (also 56 and 57); its 55-square side is 7.9457710075. We aimed for 7.98; earlier project slicing work requires at least 13 tilted squares there. A real four-tile hinged mechanism worked in a separate six-square fixture, but did not solve 58. An exact finite calculation exposes an obstruction in the proposed starting family, not a proof about all packings.

## What was different

Place two length-2 dominoes with a one-tile stagger. They touch along an edge segment; one pivots about an endpoint. This is a folding S/Z tetromino, **not** a solid 2×2 square. The two arms have individually coherent bearings, and fourteen independent bends, fourteen independent base orientations, plus movable centers create crooked interfaces. A fifteenth module is just a domino (14×4+2=58). Poses originate from an original 8×8 lattice set-packing model; no external tile coordinates or S13 pose were used.

In hinge-local coordinates the base lies in the southwest quadrant. The moving rectangle is initially [-1,1]×[0,1] and rotates clockwise 0–90°: points originally at x≤0 stay in the upper half-plane; points with x≥0 stay in the right half-plane. Thus the arms never penetrate. The centers have scale 1.000001 about the common model pivot for serialization clearance; each resulting physical unit tile is contained in the corresponding scaled ideal tile.

**Calibration, not improvement:** a fixed-base hinge with two additional physical unit-square stops collides when flat (SAT margin −0.2800) and fully folded (−0.2000). Without changing its base or stops, the hinge angle maximizing the minimum margin on a 0.25° mesh is −48.25° (margin +0.05394). All six physical tiles pass pinned v20 decimal, round-trip and default parser routes at side 3.4119412470. No claim that this is a good six-square packing.

## Why flat-start rearrangements struggle

1. **Metric-free chord test.** Let a∈[0,π/4] be a unit square's angle to its nearest box axis, c=cos(a), s=sin(a). A horizontal line at distance at most R=(c+s)/2−cs from the center cuts a chord of length ≥1; same for vertical. For 0<a≤π/4 the vertical-offset profile is a plateau of length 1/c followed by linear taper ((c+s)/2−|offset|)/(cs). At a=0, use the limiting centered full-height band. R decreases from 1/2 to (√2−1)/2. If the eight intervals [center−R,center+R] intersect in **positive length**, pick a line away from all tile edges: eight disjoint chord interiors occupy span ≥8. Therefore a strict side-<8 fit requires every such lock broken. In particular any eight centers in a band of width strictly less than √2−1 force side≥8, irrespective of how those tiles are rotated. For this uniform band, equality is also sufficient: use its midpoint, whose distance to every center is at most 0.20711; any axis-aligned squares are then cut in their interiors, not along shared horizontal edges. Nonaxis square chords cannot share a horizontal segment except through overlapping interiors. The strictly-smaller version alone suffices for the displacement lower bounds. Optional for target L: for chord length q∈(0,1], a common guaranteed band has total width min(1,√2−q), using w=c+s and minimizing w−q(w²−1) on [1,√2]. Thus for L=7.98, width strictly below √2−7.98/8≈0.41671 for eight centers also excludes a fit by choosing q>7.98/8 close enough. The reported fits use per-angle R for q=1.
2. **Exact finite starting-topology theorem.** On an 8×8 integer grid, every disjoint tiling using fourteen flat S/Z shapes and one domino leaves six holes. We enumerate all 280 distinct allowed placements (D4 shapes/directions, translations). A depth-first search covers the first remaining cell with every available tetromino, domino, or hole. It prunes only when two new row/column incidences per remaining hole would still miss the requested target. Exhaustively, the holes cannot hit 12, 11, or even 10 distinct rows+columns. A witness hits **nine**. Hence at least **seven** of the sixteen row/column lines start completely full (the six randomized instances had eight to ten). The discrete result is for the prescribed pieces on the starting grid, not for deformed hinges or arbitrary layouts.
3. **Practical displacement floor.** For an ideal flat integer-grid start, any sub-8 packing that keeps each square's identity must spread the centers of *each* full row vertically and each full column horizontally by at least √2−1. At least one member of each full line therefore needs normal displacement ≥0.20710678 from its old coordinate. For any one line, two opposite extremes contribute at least (√2−1)²/2 to the sum of squared normal shifts. Distinct rows have disjoint terms; columns count the orthogonal component. With ≥7 lines, RMS center movement over all 58 labels is at least sqrt(7/(2×58))·(√2−1)≈0.10175, even if bearings are all free. This is the ideal grid-start statement, not an assertion that moving that far suffices.

## Real comparisons

The same seven starts went through each arm: six generated with randomized set-packing costs plus the witness with the theoretical minimum seven full lines. The optimizer moves all modules' centers, bearings and hinge angles. Hard refits either keep each module intact or release every center independently at the found bearings. Only geometry accepted by all three pinned v20 routes counts.

| Arm | Best accepted side (lower better) |
|---|---:|
| Free hinges (reflattened, no ≥3° tilt in best result) | 8.000007019 |
| ≥7 hinges bent ≥6°, near holes | 8.162545975 |
| All 14 hinges bent ≥6° | 8.266392995 |
| Penalize the measured full-line chord locks, hinges free | 8.196211771 |
| Penalize chord locks plus ≥7 bent hinges | 8.237430501 |

Opening seven hinges in the allowed range forces at least 14 tiles at ≥3° from the axes; this is a deliberate stronger anti-collapse test, not a competition angle threshold. The ordinary open-hinge soft fits broke **none** of the original full-line locks. Penalizing the lock intersections altered the fits (some sampled intervals disappeared), but no extant verified packing broke all the old locks. Best tilt-constrained side was still 0.16255 *worse* than 8. This does not exclude other 58-tile packings; it argues against further shallow tweaks of these flat S/Z starts.

## Replay

From this directory, set PYTHONPATH to the project’s pinned evaluator parent and existing seam, analytic, interlace, lattice and growth utility directories; set OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1. Run:

    g++ -O3 -std=c++17 spread_exact.cpp -o /tmp/spread58 && /tmp/spread58
    python experiment.py gate
    python experiment.py 5 seven
    python experiment.py 6 chord-free

The integer output should match spread_exact.txt (stderr additionally prints the 280 placements). seeds.json freezes all seven starts; seeds.py regenerates only the six randomized starts (run in a scratch directory, as it writes seeds.json). control.csv is [x,y,angle_radians]. receipt.json records all parser outputs and per-line residuals; a missing fit is not an infeasibility certificate. All work was local.

Independent replay matched the enumeration and witness text, recovered the same hinge control, and reproduced sides 8.162546 and 8.196212 in the reported seven-hinge and chord-directed runs, respectively (rounded to six decimals).
