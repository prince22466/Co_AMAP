# The six-step interlock saves ½ unit of height, not three missing tiles

Both arrangements keep **98 true units**, two copies of the owned 49-tile quadrilateral construction. Only the interlock fits a 17.50 square. Even with **all unoccupied chamber space available**, its actual 98 squares leave room for at most 189 additional upright units. Total ≤287, short of the proposed 290. This is a necessary bound, not a 287-tile witness. No exterior tiles, alternative pairs, or score candidates were generated.

| Fixed pair | Physical width | Physical height | Nominal chamber overlap |
|---|---:|---:|---:|
| Sealed control | 8.615389731 | 17.679498640 | 0 |
| Interlock | 8.615389731 | 17.179498290 | 3 |

## Where the half unit came from

Generate the same seven-row mixed module as `research_astra_solver/quadmodule` (source hashes in preflight.json). Before the common center guard, the six upright top steps lie at height b+j/2 on [j,j+1], with b=1145/156, j=0,…,5. A second copy transformed by p ↦ (6, 2b+5/2)−p presents the complementary lower step 5−j at precisely that height. The sealed control adds ½ to the second translation coordinate.

These statements describe the **empty-space overlap**, not tile overlap. In 0≤x≤6 the first chamber's top is b+x/2; the reflected chamber's bottom in the treatment is b+x/2−½. Both other boundaries are outside this strip, checked at both endpoints for the two affine lower constraints. Outside this x range the chambers cannot intersect because the original lies in x≥0 and its mate in x≤6. Hence overlap area 6·½=3, or 3·λ² after the λ=1.0000007 guard. Only centers, translation and nominal chambers are dilated, never tile size.

## Physical checks

The independent checker reconstructs both arrangements from the last upright row and the first tilted tile of each row. It obtains both coordinate extents from individual supports and checks each against the closed form. For each of 4,753 pairs per arrangement it evaluates the exact integer support gap on all four tile normals. Minimum gap is 7/10,000,000 in each guarded arrangement. A separate transport check bounds each decimal x, y and angle error by ε=10⁻¹³ using alternating bounds for atan(5/12). On a fixed separating direction, the two center and two rotation errors together cost <6ε. Both CSVs also pass pinned v20 in decimal, pandas round-trip and pandas default reads.

## Why the real union, not the hulls, blocks 290

At side ≤17.50, the assembly needs at least 17 units of width in one direction. For a box [0,W]² with 17≤W≤17.50, phases in (½,1)² put 17²=289 markers of the translated integer lattice inside. Any proposed mount translates this open phase square on the phase torus; a D4 transform still gives an axis-aligned half-by-half phase square.

Use 16 equally spaced phases per axis, offset as in preflight.json. Any open interval of length ½ contains at least seven consecutive samples cyclically. Therefore every candidate phase square contains one of the 256 cyclic 7×7 blocks. At each sample count only **distinct points strictly inside the 98 true squares**. The integer test requires more than 4ε physical clearance to preserve the charge after transport. Each unit extends less than one unit per coordinate, so at most four nearby lattice points need checking per tile.

The smallest block maximum is **100**. Thus every mount admits a scarce phase with at least 100 occupied markers. Strict interior leaves a neighborhood for a generic perturbation avoiding all filler boundaries. Each disjoint upright unit consumes exactly one additional marker, giving at most 289−100=189. The proof does not cover non-D4 rotations, independently remounted cells, different translations between copies, or additional tilted tiles.

**Explicit witnesses.** `witnesses.json` records 12 stencil samples covering all 256 blocks. Each lists 100 distinct integer (x, y) lattice offsets with the containing tile ID. Add the sample's rational phase to the integer offsets. `witnesses.py` reproduces these charges independently from the decimal CSV centers and rational reference axes, with 10⁻¹¹ inward guard. This exceeds the transport error from the verified ε bounds, including the difference between two parsed centers. A tilted tile may carry multiple **different** markers; no marker is counted twice.

## Replay

From this directory run `sh check.sh ../../../local_replay` with the project's pinned v20 import root. The script regenerates only the two registered controls in a temporary directory, compares bytes and verifies the full receipt. No pose files other than these two generated CSVs are read.
