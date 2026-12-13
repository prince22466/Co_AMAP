# n=371: two full entrants, simultaneous versus independent clearance

**No score gain.** Two earlier legal layouts held 369 squares at sides 19.70710734 and 19.73945607. This follow-up tested whether their extra space below **19.7758033825991** could accommodate two additional unit squares. No cuts, positional restart grids, or tiny-jitter trials were used. The four complete 371-square outputs were legal but all needed side at least 20.00000820, worse than S13's 19.77630338.

| 369-tile source | Independently clear the two regions, then fit all | Clear both together, then fit all |
|---|---:|---:|
| Common/staggered witness | 20.0000081951 | 20.0000090385 |
| Mixed-source witness | 20.0000790933 | 20.0043501429 |

All four are actual saved layouts, verified through direct-decimal, round-trip and default pandas parses of the pinned v20 metric. They are **not submissions or offers**.

## Where the construction failed

* With each 369-tile source fixed and centered in the strict box, both holes for a unit square are too small even under the necessary disk-center test. Maximum nearest-donor distance is at most 0.874854 (common) or 0.923330 (mixed) under a conservative numerical cover of the entire allowed center region. At least one donor center must move by 0.12514 / 0.07666 respectively even for a single entrant; this is tied to these exterior registrations. The bound is maximum sampled clearance plus half a grid diagonal and a floating-point guard, using the 1-Lipschitz distance-to-nearest-center function. The grid was not an optimization seed pool.
* For actual full-square trials, select one pair of separated Voronoi defects per donor using *only* its local geometry (3–5 blocked neighbors per position). Each defect chooses a locally compatible sampled bearing from the existing directions. These centers are not claimed to maximize entrant side. Inserting both without moving the donors requires x widths at least 20.778/20.700 in the disk-chain test described below.
* Make a finite radial displacement around both sites, then interpolate from unit-diameter disk repulsion toward full unit-square SAT separation while allowing all 369 old and both new centers to move. The joint trial sees both entrants at once. The control fits each entrant's nearest-seed territory separately, freezing the other donors and omitting the other entrant, then merges disjoint assignments. Each pre-fit has the same summed function-evaluation caps. Both arms then share the same two target-box stages with complete square SAT, an 0.8 coordinate exploration radius per tile, and a hard full-square center refit allowed to expand the box to restore legality. The 0.8 cap applies before final hard refit. This is one controlled optimization trajectory per arm/source, not a universal feasibility result.
* **The disk relaxation genuinely succeeded.** Both joint trajectories accommodated all 371 diameter-one disks in the *strict* box. `disk_fixed_0.json` and `disk_fixed_2.json` store the two independent integer-coordinate certificates at 10¹¹ units: every squared center distance is strictly above one diameter squared and every disk clears all four walls. At these centers/bearings, restoring full unit squares immediately yields max SAT penetration **0.24977 / 0.28664**. After cooperative full-square fitting some donor centers had moved by 0.6111 / 0.4266, but the strict box still had maximum overlap 0.02249 / 0.02412. Only the larger hard-refitted endpoints were legal.
* **Wall-chain diagnostic:** sort centers by x. For an ordered pair, any nonoverlapping unit-diameter inscribed disks with fixed y separation require x difference at least sqrt(max(0,1−Δy²)). Longest ordered path plus the two half-diameter wall margins yields a necessary width for that order and transverse arrangement; swap axes for height. All four final legal geometries still have at least one such bound above the requested side. For the mixed-source joint endpoint the vertical chain alone requires **19.99997879**. This diagnoses the endpoint; it does not rule out changing transverse positions or order.

The strict target was not reached. The lane was stopped, not widened to additional sites or new cuts.

## Reproduce

From the G9 scratch/export root, using the exact prior `splice371/witness_0.csv` and `witness_2.csv` in the input folder:

```sh
sh research_astra_solver/insert371/run.sh research_astra_solver/splice371 \
    research_astra_solver/insert371/replay local_replay
```

`pre.py` / `preflight.json` contain the full-room bound, center selection, initial wall-chain and hole numbers. `motion.cpp` / `attempt.py` implement the paired experiment; `arm_0.json` and `arm_1.json` include all stages, metric receipts and output hashes. `check.py` replays the two recorded disk stages, tests all disk constraints with integer arithmetic and independently verifies the four immutable CSVs and their chain bounds; see `checks.json`.

Independent replay matched the integer disk certificates, all four pinned-route side checks and the complete checks.json bytes.
