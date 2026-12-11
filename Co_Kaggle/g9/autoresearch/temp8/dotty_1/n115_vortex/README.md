# n115 second checkpoint: whole-domain noncommuting square-frame shear loops

This is a nonrigid full-box material experiment, not an old row-phase continuation, a flux atlas, a wall latch, a single entrant insertion or a rigid graft. Use one owned exact atlas at a time (S13 n109 or n110), plus a complete analytically generated 121- or 120-site reservoir, with no protected label in the global compatibility solve. All actual poses are unit squares.

Each of five alternate charts transports all centers by a **noncommuting area-preserving** loop (S_x(a)S_y(b)S_x(-a)S_y(-b)); each (S) is a smooth analytic sinusoidal shear. Approximate a carried item's orientation by the local polar rotation of the analytic Jacobian (not by deforming the square). The control uses a single-axis commuting shear with equal global RMS displacement for every matched chart. The transformations are pose generators, not collision-free paths. Candidates are filtered by true wall supports before the graph. The original, hardened true donor poses are carried as optional baseline whenever they fit. Competing orientations, source alternatives and reservoir alternatives can all be dropped or selected jointly. No in-house coordinate at n115 and no outside material is used.

**Gate:** require a measured exact ≥111 physical squares below a requested width before considering a fitter. Full objective remains n115 strictly below 11 and then at or below 10.992.

## Result

| Nominal side | Maximum verified vortex | Maximum matched control | Best source already available |
|---|---:|---:|---:|
| 10.999999 | 110 | 110 | n110 at 10.99678339663160 |
| 10.992 | 109 | 109 | n109 at 10.94928958094337 |

All 24 cardinality MILPs finished optimal for *their finite bank*. Independent positive-overlap clique partitions are looser bounds; no claim is made for positions between sampled orbit poses or any other mechanism. Some same-cardinality legal vortex layouts include as many as three flowed poses and four reservoir poses. With a .025 near-contact threshold and an optimal donor/result correspondence, the nine equal-count vortex witnesses lost as many as 12 connections but **created none**. At the tighter side n110's raw centerwise held state loses 33 wall-crossing pose options; best recoveries from its bank reached only 85 vortex and 82 control, below the directly verified n109.

Exact parser verification is on the physical disk bytes: all 24 selected CSVs pass Decimal, Python float repr, pandas round-trip, and pandas default routes. A clean replay matched every main file and CSV byte-for-byte. The gate failed, so no full fitter, n115 candidate, score gain or upload. Retire this bank and mechanism, not the general n115 packing problem.

## Reproduce

From the G9 project root:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -Wignore -m autoresearch.temp8.dotty_1.n115_vortex.vortex submission_13.csv n115_vortex_replay
python -Wignore -m autoresearch.temp8.dotty_1.target318.witness_audit n115_vortex_replay
python -Wignore -m autoresearch.temp8.dotty_1.n115_vortex.contacts submission_13.csv n115_vortex_replay
```

Measured 8.914s wall for the original main run and 9.014s for the clean replay, using only two workers and one solver thread each. The four-route stored-byte phase took 1.200s. Stable archive `run/receipt.json` SHA-256 `ae327b6cc7732c5bdf5a85b72779484869a0bdf1539b8c5cd53710867fad4151`; `run/four_route_audit.json` SHA-256 `14922cf5f7e5fc5a56bc5994a15fe541e397105152d7c0cad8e9d5a82076f44a`.

The branch archives legal reference-count CSV representatives and both large full receipts compressed; regenerate all 24 exact CSVs by replay.
