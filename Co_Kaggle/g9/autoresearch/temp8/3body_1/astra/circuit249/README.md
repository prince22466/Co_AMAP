# Closed staircase phase slips across an occupied grain junction — n249

**No gain.** At side 15.990 the intact S13 n241 group fits (15.987117095150349…). The first useful insertion would be 242, not 249. A hypothetical n249 at 15.990 projects 0.016874171 across 32 affected counts under the pre-existing integer frame calculation, not an actual improvement. No external poses used; no Kaggle submission.

## Experiment

Give every owned donor tile one nearby nominal site by minimum squared-distance assignment to 16×16 sites. Draw closed unit-step, stair-notched polygons; map matched vertices onto the actual tile centers and missing sites onto their nominal coordinates. Select three distinct one-hole-on-perimeter circuits for which all three donor angle classes (negative/flat/positive) are active. Each also encloses two *other* nominal vacancies. These are vacancies in the matching, not proven unit-size empty spaces. Release K=17 mixed-angle squares per loop, leaving 224 donor squares as the exterior/interior obstacles. The entrant labels are not tied to their donor or even a particular edge: seek 18 arbitrary centers anywhere throughout a radius-R neighborhood of the full polygon; junction disks and nonuniform tangential sliding are included. This is different from both removing one entrant near a fixed donor and tiling the frame with nested tangent shells. The box is fixed at 15.990. The original points were rigidly recentered and dilated by 3e−9 for parser robustness.

**Control:** both arms start with the same 15 legal squares on a closed staircase. When frozen, no 16th square of *any bearing* has its center in the radius-0.025 circuit tube. With those 15 released, a finite-pool clique search **starting empty** returns 16 in that same tube. All 15 and 16 saved raw, pandas round-trip, and pandas default routes pass; neither beats S13 (both baseline sides 4). This tests local space redistribution rather than general record quality.

**Single circuits:** arclengths 19.2433 / 19.4401 / 19.1599 appear long enough for an 18th tile. For R=.025 all three have guarded continuous capacity ≤17, with arbitrary entrant bearings and possible off-circuit obstacle motion ≤.002. At R=.075 the optimistic continuous bounds rise to 19/18/19; strict sampled placement pools (500/799/675 poses) still had maximum 17. These last results alone do not rule out a continuous improvement at .075.

**Paired circuits:** release the **union** of donor tiles and allow entrants to use either loop, even at shared junctions. Union sizes 24/28/25; single counts must not be added because they share donors. Covering the full two-loop tube of radius .015 certifies guarded maxima **24/28/25**, exactly the released counts. At .025 the covers give **25/29/25**: the first two remain open by one, not proven attainable. At .075 the sampled pairs reached 24/28/25 and had independently reduced strict conflict-clique color bounds of the same sizes; no actual 242. The saved real 241 fixtures retain the recentered source and all verify at 15.98711714011, ∼4.50e−8 *worse* than S13, not near wins. No broad nonlinear runs after preflight.

## Why the continuous screen is conservative

Subdivide each polygon segment into center pieces of length h≤.027 and orientation [−π/4,π/4] into 32 closed equal bins; square symmetry covers all bearings. The entire square footprint is within Hausdorff δ=h/2+R+(√½)π/(4·32)+1e−8 of its midpoint representative. This follows by the circumradius bound on rotation. It covers circular neighborhoods of every endpoint, including corners. Every center cell can hold at most one unit square because its center diameter h+2R is <1 and unit incircles must not overlap. Overlapping cell labels are harmless: assign each actual square to a single containing cell.

When a representative violates a wall by more than δ+.00200001, discard it. When a frozen tile overlaps such that every candidate separating direction penetrates by more than δ+.00200001, discard it: all Minkowski-difference facets contain a ball of that radius about the origin. Every support changes by ≤δ+.002 under the permitted movements, even if both tile orientations change. Likewise two retained representative states that penetrate by more than δ₁+δ₂ cannot be occupied together. Extra wall slack is conservative. Ordinary double trigonometry plus explicit guards is used; this is **not a directed-rounding or rational certificate**.

For singles compute the earliest subsequent circular cell with *any* possible relative bearing; an optimistic suffix-min envelope gives an ordered lower bound for each next occupied index. If K such jumps cannot complete one circuit, K entrants cannot fit. For pairs construct explicit covers of the retained 2D center cells by cliques of unavoidable conflicts: every pair of cells and *all* retained bearing-bin pairs within each clique must collide. `verify.cover` independently recomputes facet margins for every claimed cell pair and checks complete, nonduplicated coverage. At R=.015, the three pairwise covers check 1,205/1,194/1,090 cells; their smallest excess margins over the guards are >.0018187/.0003971/.0002767 respectively. Cover results say nothing about other circuits, arbitrary hole positions or larger deformations. The widths quoted are sufficient tested radii, not maximal radii.

## Replay

Run in a scratch copy. Requires numpy/scipy/pandas, g++ and pinned v20 on PYTHONPATH. No external data or coordinates beyond pinned local S13.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=../../../local_replay
python replay.py ../../../s13.csv > /tmp/closed_stair.json
cmp /tmp/closed_stair.json receipt.json
```
