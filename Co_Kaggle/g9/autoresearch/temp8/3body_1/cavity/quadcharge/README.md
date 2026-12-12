# A reserved 49-square chamber costs at least 50 markers

The owned `research_astra_solver/quadmodule` example packs 49 mixed squares where the two single-bearing controls pack at most 47 or 48. This local advantage cannot beat the ordinary grid by assembling **whole, sealed copies** and filling the rest with upright units.

**Scope.** In an axis-aligned box of side W, reserve the entire quadrilateral Q for each of m copies, carrying exactly 49 tiles each. Translations, quarter-turns and reflections in the square's symmetry group (D4) are allowed. The chambers must lie inside the box. Neither another chamber nor any outside upright unit may use their interiors, even the empty parts. All interiors are disjoint; shared edges are fine.

Take the pinned rational halfplanes in `check.py`. For 0 ≤ x ≤ 7 the top is U(x) = x/2 + 2290001603/312000000. The lower edge is the larger of

- 5x/12 − 10000007/62400000,
- (29/2)(x − 25110017577/3770000000).

The span H is the minimum of two affine functions, hence concave. The exact values at x = 0, 6, 7 are 30000021/4000000, 32000021/4000000 and 710008729/120000000. Thus H > 7½ throughout [0,6] and H > 5 throughout [6,7].

Consider any generic translate of the integer lattice. Its first seven positive columns have x = t,…,t+6 with 0 < t < 1. Each of the first six holds at least seven interior markers. Pair consecutive columns. The two distances from their tops to the first marker below differ by ½ modulo 1. In one column the distance is at most ½, so even the eighth marker is strictly inside. Each pair contributes at least 15. The last column contributes at least five: **3×15 + 5 = 50**. This charges Q, not its 49 individual tiles. Any D4 transform of the translated lattice is again a translated integer lattice, so one global phase works for every copy.

Set k = floor(W) and place the box at [0,W]². Each lattice-phase coordinate in (W−k,1) leaves exactly k markers per axis. This open phase square has positive area. Avoid phases meeting any of the finitely many boundaries or integer-aligned local origin lines, a measure-zero exception. Each upright filler then contains exactly one marker. With f fillers we obtain 50m + f ≤ k², hence **n = 49m + f ≤ k² − m**. This does not cover interlocking empty chambers, other rotations, additional tilted fillers or different modules.

**Replay.** Python standard library only. From here `python check.py | cmp - receipt.json` verifies the algebra from embedded constants. Use `python check.py ../../../research_astra_solver/quadmodule | cmp - receipt.json` to also authenticate both prior JSON receipts and compare the stored halfplanes and count. No pose files, search, fitting, or new scores.
