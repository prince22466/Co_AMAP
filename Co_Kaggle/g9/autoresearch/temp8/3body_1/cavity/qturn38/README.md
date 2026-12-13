# One extra unit from a joint quarter turn: n37 → n38

**Result: impossible in this specified family at side 6.605.** The 37 original physical units are preserved, each either unchanged or turned 90° about the same arbitrary pivot; the 38th must be the second copy of one identity. This is not a bound on n38 with independently moving centers/bearings, other rigid motions, or a differently mounted source. No score offer, transfer, CSV submission, or Kaggle run.

## Why this could have worked

Keep the original S13 n37 in its already-centered coordinates. Its actual side is 6.5986196092443654, so it fits the box with 0.0063803907556346 total side slack. Rotating a group, rather than inserting one square beside an immovable donor, can let two new copies occupy different regions of one blocker's old footprint without losing the blocker. We first tested that mechanism on two real, axis-aligned squares.

| Test | Result |
|---|---|
| Prescribed positive transform and box, new square alone | Neither transformed square can be inserted. |
| Same transform/box with collective movement | Three true squares fit, side 2.2 (raw, pandas round-trip, pandas default). |
| Shift just the fixture box vertically | Original two fit, but collective growth fails for this prescribed transform. |
| Real n37, pivot at box center | Zero admissible doubled identities. |
| Real n37, all pivots, collective or alone | No n38. All pivot-cell boundaries included, not inferred from midpoint samples. |

Fixture: old B=(0,0), A=(6/5,0); g(x,y)=(-y,x−3/5). Both gA=(0,3/5) and gB=(0,−3/5) overlap old B, but old A, gA and gB have a 1/5 separating surplus on a face axis. The positive box is [−.5,1.7]×[−1.1,1.1]. The negative box changes y to [−.95,1.25]; gB is then out.

## How every pivot was checked

A quarter turn about an arbitrary pivot has form g(p)=Rp+t, R(x,y)=(−y,x). The unrestricted pivot gives unrestricted translation t. A square's orientation is unchanged modulo 90°, so no approximate angle addition is needed. Outside t∈[−8,8]², no transformed source tile can stay inside the fixed box; both checkers verify this from actual wall supports.

For each one of the 37 double labels r, retain its old square and turn its second copy. If the transformed i strictly overlaps the old j, j must be transformed as well. If a path of such implications reaches a tile whose transformed footprint crosses a box wall, or a nonempty path returns to r, the proposed double is impossible. A self-loop on an ordinary moved label is fine: it simply replaces its own old pose. If neither obstruction occurs for exact graph data, the minimal reached set suffices: old-old and new-new pairs were legal in the source, all remaining new-old pairs were tested. Adding optional moves cannot rescue a forced obstruction.

* **Adaptive generator, `run.py`:** shrinks convex separating-axis overlap regions (never enlarges them) using interval-certified normals and integer arithmetic. A guaranteed edge is strict for every translation throughout a **closed** rectangle. Wall exclusions similarly use outward guards. All 37 roots died over 703 leaf rectangles, 937 tests total, maximum depth 6; 234 matched midpoint tests yielded no candidate in either clone-alone or collective variants. The midpoint data alone is not a proof.
* **Independent replay, `check.py`:** uses all eight physical normals from the four source bearings instead of the generator's pairwise half-planes. Each moving/stationary projection extent is enclosed using 55-digit intervals and outward integer rounding. It checks every one of 4,096 equal closed rectangles of side 1/4 and runs a positive-length transitive closure to test each doubled label. Of 151,552 root–cell combinations, 131,664 died on the root's wall, 1,218 on its own overlap, 18,393 on a forced path to a wall, and 277 on a forced nontrivial return to the root (assigned in this priority, not disjoint geometric causes). No unresolved cell, edge or point remains. Distinct p from either neighboring cell on a shared edge faces each cell's guaranteed obstruction; no measure-zero inference is used.

The source is the shipped S13 with SHA-256 `ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616`. The loader hashes that file for provenance but only parses the n37 group, stopping immediately after its 37th row. No n38 pose or outside construction was used. The pinned v20 notebook SHA is `62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703`.

## Replay

From this directory, with the original S13 CSV and local pinned evaluator import root:
```sh
sh check.sh ../../../s13.csv ../../../local_replay
```
Only local inputs, Python, NumPy, pandas and mpmath are needed. No network. The capped search finishes far below its two-thread/120-CPU-second limit; the independent audit is validation, not a second geometry search.

