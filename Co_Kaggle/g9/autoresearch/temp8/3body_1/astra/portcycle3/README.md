# A contact normal does not specify *where* two squares touch

Synthetic calibration only. No competition group, archived packing, fitting procedure, or public coordinates used. This is a decoder test, not an improved packing. All lengths are in unit-square side lengths.

## Experiment
Start an outward-facing unit square at each vertex of the counterclockwise triangle `(0,0), (14,0), (5,12)`, first scaled by 1/16, separately by 1/20. Its inner side follows the triangle direction for one unit, past the next vertex. The next tile's start corner touches that side at the next vertex. Every side meets exactly one such next corner; the three physical tiles are the only tiles so these three separating-line checks cover every pair. The two fixtures have identical ordered face/corner incidences, signed contact normals, and square orientations. They differ in contact location and physical bounding box.

**What the decoder sees.** It knows that each tile's incoming contact is its inner-face start corner, that its outgoing contact is a port on the same unit face, and the three signed inward normals (therefore ordered oriented tangents). It optionally gets only AB's containing floor-quantized bin of width 1/64. It sees neither the triangle vertices, true ports, physical box side, scale, nor tile centers. The center-free function in `decoder.py` returns *intervals*, not a claim that the unknown geometry is uniquely determined. One representative is chosen at their shared midpoint. The fixture generator, exact truths and held-out comparisons live in a different module.

## Falsifiable prediction
For unit tangents t_i and corner-to-port distances d_i in (0,1], a true closed circuit requires sum(d_i t_i)=0. Its one-dimensional nullspace gives d_AB:d_BC:d_CA=14:15:13. The upper endpoint of each port comes from the actual physical face length, not an arbitrary scale prior. Without any port observation the ranges are (0,14/15], (0,1], (0,13/15]. With the one observed bin the two hidden port intervals have widths **15/896** and **13/896**. Both reference pairs fell in their intervals. The representative's largest absolute withheld error was **15/1792**. The four negative controls cross AB from one fixture with a *quantized*, independently withheld BC or CA from the other. All four are impossible by exact interval separation, minimum gap **5/32**. Normals alone admit both fixture scales and therefore cannot reject any of those individual BC/CA observations. This is conditioning on a real piece of geometry; the decoder cannot invent the observed AB port or predict it from normals alone.

## Physical verification and serialization
`replay.py` checks rational dot products for all three pairs: each possible pair uses an actual square face and only one of the opposite square's corners lies on its line. It repeats this for both source triangles **and both decoded midpoint representatives**. Exact squared edge length is one, adjacent axes are orthogonal; no center distance approximation. See raw and guarded CSVs and `receipt.json` for the four exact rational sides and 24 transport checks. Each guarded CSV contains *literal unit squares*; multiply only their centers by 1+10^-12 to absorb floating parsing, not the tile sizes. This opens tiny gaps; the guarded rows do **not** make exact-contact claims. Rational witnesses, not the guarded exports, establish contact incidence.

| Assembly | rational box side | guard passes |
|---|---:|---|
| first source | 2777/1040 ~ 2.67019231 | 3/3 |
| first decoder | 311609/116480 ~ 2.67521463 | 3/3 |
| second source | 133/52 ~ 2.55769231 | 3/3 |
| second decoder | 297569/116480 ~ 2.55467891 | 3/3 |

Unguarded: the literal-decimal route accepts both decoder outputs and the first reference, but not the second reference. Both pandas modes reject every unguarded export for certified subprecision overlap. Guarded: literal, pandas 2.2.3 round_trip and pandas default all pass all four; maximum width change from exact geometry is below 1.4e-12. Width changes from choosing a bin midpoint rather than the true port are *different* and can be about .005; neither sign indicates a competition improvement.

## Replay
From the workspace root with pinned `local_replay/autoresearch/common/metric_v20.py` on PYTHONPATH:
```sh
sh research_astra_solver/portcycle3/replay.sh
```
For another checkout set PYTHONPATH to the parent of the reviewed `autoresearch` package. The metric loader enforces notebook SHA256 62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703. Replay regenerates all synthetic coordinates and compares the eight CSVs and receipt byte for byte. `SHA256SUMS` includes the decoder, numerical replay, checkpoints, and this note. No source submission is required.
