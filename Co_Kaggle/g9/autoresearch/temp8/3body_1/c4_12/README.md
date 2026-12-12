# n12: selecting the deepest orbit collision first did not reach 3.992

**Inconclusive. All 32 target runs stopped at their 512-node cap.** No twelve-square witness at 3.992, no numerical exhaustion of a target triplet, no score or submission change. A successful twelve would have saved ≥0.0023094 over the side-4 grid. The three wider controls below are not competitive.

| Separate feasibility check | Actual worst of three v20 widths | LP nodes |
|---|---:|---:|
| Analytical 12, centers guarded | 4.049373385096080 | 0 |
| First orbit unknown, other two fixed | 4.049373385096080 | 6 |
| Cold: all three orbits unknown | 4.049467086361506 | 6 |

The cold solve put the turned orbit in the corners instead of the center. All nine control parses pass, including the independent wall, self-orbit and cross-orbit tests. The controls deliberately leave more than four units of width. No previous packing coordinates were loaded.

## Why twelve reduce to six position coordinates

Require quarter-turn (C4) symmetry about the center. J denotes a 90° turn. A representative p in the closed first quadrant generates p, Jp, −p, −Jp. A square's bearing is unchanged modulo 90°. For each of three fixed bearings, only the representative's two center coordinates are unknown. This restriction is substantial: no asymmetric layout is sought.

* **Inside one orbit:** write (u,v)=R(−θ)p. The best gap between adjacent copies is max(|u+v|,|u−v|)−1 = |u|+|v|−1. The diametrically opposed gap is 2 max(|u|,|v|)−1, no smaller. Choose any signed combination σu+τv ≥ 1+G.
* **Between orbits i,j:** every one of the four relative rotations k must pass. At least one signed face normal n from either bearing must satisfy n·(pᵢ−Jᵏpⱼ) ≥ (1+|cos Δ|+|sin Δ|)/2+G. These four tests cover all sixteen physical pairs. Equal bearings give four distinct signed directions, otherwise eight here. Only exact same-bearing direction duplicates are removed. A representative on an axis can have two quadrant choices, and equal-bearing orbit labels can be swapped: this is **not** global symmetry deduplication.
* **Walls:** every coordinate lies in [0,W/2−(|cos θ|+|sin θ|)/2−G], G=10⁻⁷. The 15 self/cross disjunctions and these intervals represent continuous translations within the C4 restriction for the prescribed angles. This does not mean the branch tree was explored fully.

The fixed-bearing feasibility LP checks the walls and the faces selected along the current path. If geometrically incomplete, branch on either the worst actual gap or the first failed condition in a fixed order. Both arms queue all alternatives for that condition in descending current-gap order, depth first. A bad current gap is not a reason to prune a face. Reported infeasible LPs are taken as dead branches, without formal infeasibility certificates. Tolerances, the 16 triplets, budgets and source pins are in PLAN.md.

| 16 target triplets per arm | Worst gap first | First violation |
|---|---:|---:|
| LP nodes | 8,192 | 8,192 |
| Solver-reported infeasible leaves | 6,826 | 6,984 |
| Feasible LPs still requiring a branch | 1,366 | 1,208 |
| Queued but untested branches | 272 | 340 |
| Fully exhausted triplets | 0 | 0 |
| Legal target witnesses | 0 | 0 |

Queue totals are **not comparable amounts of remaining work**: one entry can have many descendants. Both arms' best stored incomplete state had a worst penetration of 0.009432063681 at half-angle tangents (0, 1/80, 1/80). A failed relative-orbit test represents four physical collisions, not a smaller legal side. No superiority or impossibility follows. Entire run 16,396 LPs including controls and 12.27 process CPU seconds, no follow-up fit.

## Analytical control

Let tan(θ/2)=1/80, c=6399/6401, s=160/6401 and h=c+s. Take the four turns of Rθ(.5,.5) with square bearing θ. This forms a centered 2×2 square, with self gap exactly zero and top vertex (c−s,h). Place two upright units at (±.5,h+.5) and rotate their centers through the other quadrants. They touch one another, and the turned center's top vertex touches the right unit's bottom. The perpendicular arms stay disjoint: on top |x|≤1 and on either flank |x|≥h>1. Hence nominal width 2+2h; multiply centers only by 1+2·10⁻⁶ and allow 0.0001 extra width for the controls.

## Recheck without any solve

    sha256sum -c checksums.txt
    ./run.sh out audit

The static audit checks every trace hash, LP-feasible point against its active inequalities, the signed alternative sets including equality deduplication, branch choices, complete child lists, and the exact outstanding DFS queues. It reconstructs bearings from the half-angle formula and cross gaps from projected vertices. Labels of infeasible LPs are counted, **not independently certified**. For the three saved CSVs, all three v20 routes are replayed and each of the 66 physical pairs is separately checked using 55-digit arithmetic on each parse. No target endpoint file exists. To reproduce the registered search separately, use `./run.sh NEW_DIRECTORY run` with the original helper modules; an optional third argument overrides the local_replay evaluator root. LP bases, ties and timing can depend on the SciPy/HiGHS version.
