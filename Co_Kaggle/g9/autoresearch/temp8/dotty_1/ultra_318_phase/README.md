# n318: continuous phase boxes, a third bridge, and shared-phase compatibility

**No offer and no credible 318 core from this checkpoint.** Tests proceed at L = 17.99995, then L = 17.9844. No S13 or external coordinates. The bounds below apply to the stated labeled rack architectures and translation boxes. They do not prove n318 impossible or cover all widths below 18.

## Continuous capacity bound

Start with the two prior analytically generated tilted racks: centered +45°, and independently phased −29° with the exact monotone slip rule. Unlike the prior frozen model, **each rack translates over its own continuous x/y rectangle**. A third-domain variant permits a sparse 18.435° band, with nominal labeled sites lying within 1.10 of the specified diagonal line and its own independent x/y translation. Either model may select any subset of its rack sites and place all remaining squares at arbitrary axis-aligned centers. The third band is not a continuous arbitrary-angle region.

Keep every labeled tile that could enter the box at some allowed phase, then intersect its individual phase interval with wall containment. Keep only robust conflicts: when no relative shift can separate a pair on any of its four axes, or two tiles of the same rack would require incompatible shared wall-phase intervals. This safely overestimates possible combinations.

Each saved strike/min-cut budget from the previous checkpoint remains valid for any phase once recomputed. For each tile, the summed vertical chord profile is piecewise linear in its x displacement. Minimize the **sum** over its interval by evaluating both endpoints and every included translated corner/plateau break. Do the same horizontally. Count a marker hit only if the point is strictly inside the tile for *all* four corners of its admissible phase rectangle; convexity implies the entire rectangle is covered. These are conservative lower coefficients for each cut, even though taking minima independently across tiles lets each tile favor its own phase. The LP nevertheless closes these continuous neighborhoods. The explicit nonnegative dual combination includes a correction for any leftover coefficient error. All arithmetic has numerical shear/chord/marker guards; it is not directed interval arithmetic.

## Closed and unresolved boxes

Radii below are in world x/y units for **each** independently translating rack, not angle tolerances. The number in the cap column is the highest guarded LP value among covering closed leaves, or the root value for a single leaf.

| L | Model | Independently continuous world phases | Guarded covering cap | Conclusion |
|---:|---|---|---:|---|
| 17.99995 | Dual rack | All four coordinates in ±0.010 | **317.951325739** across three closed leaves | Fully closed |
| 17.9844 | Dual rack | All four coordinates in ±0.010 | **317.560265978** | Fully closed |
| 17.99995 | Three racks with bridge | All six coordinates in ±0.005 | **317.336440** | Fully closed |
| 17.9844 | Three racks with bridge | All six coordinates in ±0.010 | **317.781445** | Fully closed |

The strict dual root initially had bound 318.193, but two bisections produced a complete disjoint three-leaf cover with every cap below 318; this is not a point sample. The wider three-rack ±0.020 boxes remain unresolved (22 frontier leaves each after 21 expanded nodes). This does **not** make them viable. The separate closed nested boxes remain valid closures even though the coarser 21-node frontier did not isolate them.

## Composition preflight, not pose fitting

- The two leading representative centers in each unresolved three-rack frontier were tested with selected integer tilt subsets. Their best *physically compatible tilted cores* had actual fixed-core strike upper capacities of **288** at 17.99995 and **286** at 17.9844. The ordinary legal lower assemblies for checked representatives are respectively **148 at 17.9158760006** and **142 at 17.4758980758**, accepted by all four local pinned v20 routes. The difference is real: a conditioned strike upper is not a simultaneous physical placement.
- A separate continuous common-phase subproblem selects subsets using the broad ±0.020 relaxation rather than fixing phases first. It then intersects the actual chosen wall intervals and checks separating face feasibility for every candidate across racks. All **six** selected high-relaxation subsets (relaxed counts 320 / 319) fail a necessary common-phase test. Five contain a pair with no possible signed separator in their joint wall-phase intervals; the sixth fails the mandatory-separator LP by an audited common slack upper of **−0.02083556**. Each no-good cut asserts only that the very same selected subset is impossible in that box. These failures do not close every remaining subset or phase.
- Independent audit: all archived closed boxes and complete partition volumes rechecked; 128 shifted chord minima matched independent polygon-edge clipping (worst discrepancy <9e−15); all eight physical representative cores had their recorded strike caps independently reproduced. Both actual lower CSVs pass direct decimal, Python float strings, pandas default, and pandas round-trip, with physical hull and signed gaps checked.

**Stop criterion applied:** No concrete compatible tilted core reached even the necessary strike capacity 318, so no numerical completion, resizing, or score candidate. Do not spend fitting CPU on these specifically tested racks. Continue this approach only with a new interlocking design or a tighter shared-phase/selection model that actually delivers a legal fixed core with independent strike cap ≥318 and promising axis center-window feasibility. The wider phase boxes are conditional unresolved regions, not a reason by themselves to keep scanning.

## Replay

From the G9 project root, keep the old fixed-bank receipt (it supplies only
strike definitions) available. In the draft PR the large archived reports
are compressed; decompress the old input first.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
B=/tmp/n318-fixed-bank.json
gzip -dc autoresearch/temp8/dotty_1/ultra_318/bank_run/report.json.gz > "$B"
R=/tmp/n318-continuous-phase
python -m autoresearch.temp8.dotty_1.ultra_318_phase.phase "$B" "$R/verified"
python -m autoresearch.temp8.dotty_1.ultra_318_phase.cohere "$B" "$R/coherent"
python -m autoresearch.temp8.dotty_1.ultra_318_phase.audit "$B" "$R/verified" "$R/coherent" "$R/verified/audit.json"
```

The archived proof does not depend on fresh bounded MILP selection returning
the same incumbent. Primary artifacts: `verified/report.json.gz`,
`coherent/report.json`, `verified/audit.json`, and the two physical lower CSVs.
The parent replay produced byte-identical phase and coherence reports,
the two witness files, and the independent audit.
