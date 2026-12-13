# Post-hoc n=29: moderate angles help this start family; they do not recover the packing

**Not a blind result.** We examined the n=29 target only *after* freezing the earlier blind experiment, to diagnose the defect and design this matched test. No target coordinates, site assignments, seeds or target-derived transforms were fed to optimization. The optimizer starts with the S13 n=28 donor, a new full-size entrant and newly generated arrangements. The best **5.98691349876** is worse than the sealed blind best **5.97409788333**, and misses **5.9404501164**. No other group or submission was attempted.

### What differed in the held-out target

Using a physical separating-axis contact gap <10⁻⁵ and “tilted” >5° from a wall axis:

| | Blind best | Reference, diagnosis only |
|---|---:|---:|
| Tilted squares | 9 | 14 |
| Contacts within their connected component | 9 | 22 |
| Independent cycles (edges − vertices + 1) | 1 | 9 |
| Touches an enclosing wall | No | Yes |
| Axis–axis / mixed contacts | 29 / 12 | 16 / 10 |

The reference is not just the same contact graph at lower angles. Its nine similarly oriented tiles near −20.8° have 12 internal contacts. **Nine are offset along the edge** (offset between 0.02 and 0.98 tile widths); only three are nearly face-aligned. Even after optimizing translation, the nearest single regular unit lattice at that bearing misses their centers by **0.258 unit RMS**. The four more tilted tiles have three internal contacts. The opposite-bearing tile sits inside the box and touches two tilted and two axis-aligned squares. These observations informed this post-hoc hypothesis, not a reconstruction from reference coordinates.

### Matched experiment

Generate 15 squares in four independent wall/corner banks from integer staircase shapes. Flood-fill a connected 14-site rotated patch from a wall; choose sites by overlap costs and adjacency. Across 1,250 bank draws and 24 wall phases each, select **333 shared bank/phase specifications** using a balanced union of both angle regimes and independent broad samples. Match the 28 donor labels plus entrant to each generated scaffold with minimum-cost assignment and move them 97% toward the proposed poses. The two arms share tile counts, bank geometry, dimensionless phase, angular quantile/sign, solver, center freedoms, loss, refits and evaluation caps. Their only designed arm difference is the seed-bearing interval: **17–27°** vs **36–45°**, which also changes the rotated-site centers.

1. Initially give the 14 tilted sites one common bearing, then release all angles and centers. Use true-intersection-area descent and an all-center LP with pinned three-route revalidation.
2. On those exact bank/phase IDs, add articulation: start with a nine-site main sheet, a four-site independently turned subpatch and a counter-rotated interface tile. Four deterministic role variants per pair; equal budgets/optimizers in both arms. Release the group constraints and finish with SAT and all-center LP. This is a follow-up on the same starts, not independent evidence.

| Experiment | Matched pairs | Best moderate, v20 | Best high-angle, v20 | Raw LP paired moderate / tie / high |
|---|---:|---:|---:|---:|
| One connected sheet | 333 | 5.99757981632 | 6.00000040000 | 248 / 11 / 74 |
| Articulated sheet | 1,332 | **5.98691349876** | 5.99625161151 | 1,114 / 3 / 215 |

Paired raw LP comparisons use tolerance 10⁻⁶ and are not separate exact-metric wins. All four saved winners replay on pinned decimal, pandas round-trip and pandas default routes. Lower starting angles win more pairs, but **do not** beat even the earlier blind layout. The single-sheet moderate winner reached 14 tilted tiles, 16 internal contacts and a wall touch. The articulated moderate winner finished with 11 tilted tiles, 16 internal contacts, and no wall touch. Encouraging the right role counts at the start did not make their registrations survive the refit. This evidence does not justify transfer to a different count.

**Next testable hypothesis, not a result:** vary tangential row registrations independently inside the moderate-angle component rather than enumerating more rotations of the same regular lattice. Positive evidence would require a legal reduction in side as well as a genuinely staggered contact pattern.

### Replay and boundaries

```sh
sh autoresearch/temp8/3body_1/cavity/post29/run.sh submissions/submission_13.csv /tmp/g9-post29 .
```

`run.sh` **does not run either reference-reading diagnostic**. Its optimization code calls only the n=28 reader, which stops at that group’s last row. `diagnose.py` / `phasetest.py` and their coordinate-free `diagnosis.json` / `phases.json` receipts are kept separate for the explicitly post-hoc analysis. `registration.json`, `hinge_registration.json`, `seed_specs.json.gz`, the four compressed per-pair files and `checks.json` record the search. Rebuildable `.so` and `.npz` files are not needed for distribution. `check.py` replays the four final CSVs and recalculates physical contacts and paired tallies.

Independent replay matched all four validated witnesses and structural recounts.
