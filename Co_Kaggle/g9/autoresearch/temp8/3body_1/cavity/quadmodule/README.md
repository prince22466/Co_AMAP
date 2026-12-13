# A finite chamber holds 49 mixed squares, but only 47 or 48 at its constituent bearings

**Local geometric result, not a G9 square-score improvement.** In one finite, rational quadrilateral, we constructed 49 true unit squares: 21 upright and 28 with axis vector (12/13, 5/13). In that *same* quadrilateral, the exact optimum when every square is upright is **47**, and when every square instead uses (12/13, 5/13) it is **48**. Both upper bounds permit arbitrary center translations; they do not assume a single lattice or common row phase. We do not exclude an untested third common bearing, nor claim 49 is optimal for mixed bearings.

![Three lower witnesses in one chamber](module.svg)

The chamber area is 22428131399350989769/403200000000000000 ≈ 55.62532589125. Its world-axis extent is 7.422624 × 11.211317, so the 49-tile chamber density is ≈88.09%. The official square-box metric enclosing just the mixed tiles is 10.30769860769; the ordinary 7×7 grid already holds 49 in side 7. The local count difference cannot be added to a submission score.

## Independently generating a finite two-bearing module

We used the *general row-to-column conversion* in [Hong Duc Bui’s 2025 packing paper, §3](https://arxiv.org/html/2508.04603v1), not data or poses from any external competition layout. The published asymptotic waste bound does not predict the result at these sizes. Our finite construction and proofs are as follows.

Let e=(c,s)=(12/13,5/13), f=(−s,c), and start each inclined row with displacement d=(g,(1+s g)/c), g=1/13 for this case. Since f·d=1, adjacent row supporting lines are one unit apart. The seven squares of a row step along e. In zero-based column j<6, replace the inclined squares starting at row tⱼ=ceil((j+1)(1−c)/g) by upright squares centered at x=j+½; choose the first y so the upright top support touches the preceding inclined row's bottom support, then step vertically by 1. At row tⱼ, all unconverted inclined squares to its right have left extent ≥j+1. Earlier rows lie beyond the inclined separator. The seventh column stays inclined. We use seven rows. Finally apply the rational factor 1.0000007 to **centers and chamber only**, not tile size, giving positive rational separation and containment margins even after export.

The exact chamber in world coordinates has halfplanes a x + b y ≤ d with:

| a | b | d |
|---:|---:|---:|
| −1 | 0 | 0 |
| 5/13 | −12/13 | 10000007/67600000 |
| 1 | −2/29 | 25110017577/3770000000 |
| −1/2 | 1 | 2290001603/312000000 |

`exact.json` includes the rational vertices. All centers and rational bearing vectors are in `{mixed,upright,slanted}_rational.json`.

## Why the single-bearing upper bounds are exact

Transform the chamber into the tested bearing's coordinate frame, then erode it by the axis-aligned half unit square. The resulting convex polygon C is *exactly* the feasible-center set for that bearing. For a chosen lattice phase, consider parallel marker lines spaced by 1. Every such tile covers one selected line, using a consistently half-open horizontal span. The y-intervals of all tiles assigned to one line have disjoint interiors: even a tile whose left edge hits the line has interior immediately on the same side. Their union fits in the vertical chord of C plus the half unit square. Thus the number on each line is at most the floor of that chord length. This permits **independent vertical phases on every line**, not just points on a global grid.

* Upright: a rational line phase yields capacities **7+7+7+7+7+7+5=47**.
* Slanted: in its own frame (coordinates swapped), a rational phase yields **7+7+7+7+7+7+6=48**.

Exact rational positive-clearance constructions attain both counts. `check.py` independently recomputes the chord capacities by cutting C with a center strip of width 1 and solving its rational linear extrema, rather than forming the Minkowski hull used in the original screen. It also checks all true rational corners and all pair separations, and validates all three literal CSVs with the pinned v20 decimal/round-trip/default routes. All pass.

The preregistered finite family had 1,029 discrete combinations, of which 719 passed the practical 4–12 extent screen. One yielded simultaneous *strict certified* upper gaps at both constituent bearings under the tested marker phases. Other chambers may admit sharper certificates; their numerical screens were not impossibility proofs.

## Why this was not naively transferred to n730

For a fixed **wall-aligned** chamber inside a side-27.5 square with all other tiles upright and outside the entire chamber, at most **722 total units** fit. This is not a universal bound on n730, a numerical search there, or a claim about straddling or differently oriented complement tiles.

On a chamber transverse band of width w≈6.846159 the vertical chord length is 7.50000525+x/12 in chamber-relative x, strictly greater than 7.5. Modulo 1, the set of horizontal phases giving seven generic vertical lines in this band has measure w−6≈.846159; translating the chamber just rotates this phase interval. The set of phases giving exactly 27 lines across the enclosing 27.5 square has measure .5. Their intersection therefore has measure at least .346159 irrespective of placement; choose an interior phase avoiding all boundary coincidences. On seven of its 27 lines, even combining both free components leaves strictly less than 20 units of vertical length. Hence those lines contribute at most 19 upright tiles each; the other 20 lines at most 27 each. The exterior upper is 7×19+20×27=673; 681 are needed alongside the 49 for n730. This finite hypothesis misses by at least eight units, despite beating both local matched controls. The original n730 S13 side is about 27.511839. No periodic tiling, global assembly, or Kaggle upload was attempted.

## Replay

```sh
d=research_astra_solver/quadmodule
sh "$d/run.sh" "$d/replay" local_replay
# Or verify only the saved certificates and CSVs:
PYTHONPATH=local_replay:seam:research_astra_solver:research_astra_solver/compact \
  python "$d/check.py" "$d"
```

Files: `freeze.json`, `mod.py`, `exact.py`, `check.py`, `scope.py`, `diagram.py`, `run.sh`, `screen.json`, `exact.json`, `checks.json`, `scope.json`, `module.svg`, three `{mixed,upright,slanted}.csv` and three similarly named `*_rational.json`. The float screen selects hypotheses only; all stated capacity comparisons use exact rational evidence. The square-box v20 metric separately checks the exported numeric CSVs.
