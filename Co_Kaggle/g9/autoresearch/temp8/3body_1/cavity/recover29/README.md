# Blind 28 → 29 recovery: real gain over a grid, missed the gate

**Best verified side 5.974097883326066; required ≤5.9404501164.** This recovers **39.15%** of the known sub-grid improvement, not the required 90%. It is a legal, blind partial recovery, **not an improvement over S13 n=29**. No target poses or target description were read; no n=54 → 55 run, Kaggle upload, or aggregate-score claim.

| Paired experiment | Starts per objective | Best SAT penetration | Best intersection area |
|---|---:|---:|---:|
| Symmetry-guided (donor, rematched, blended) | 96 | 6.00000043348 | **5.97519243559** |
| Release symmetry; pool **both** preceding winners | 320 | **5.97409788333** | 5.97411219845 |
| Alternate, asymmetric staircase allocation | 112 | 6.00000140025 | 6.00004294631 |

The result that transfers is a division of labor: the area objective **found** a sub-grid starting arrangement that SAT missed in this paired screen. It was not the better final polisher once both objectives started there. Recovery is still 0.03364777 short in side; do not promote the configuration as an answer to the benchmark.

### Blindness and paired conditions

`donor.py` stops after square_id 27 of n=28. The only repository poses admitted were those 28 squares; the new square is unit size throughout. The original source group SHA-256 is `64eb5d18b19482328ec39da089dd6200bde5e419f9df35495b8c251f73fe793a`. We used the stated threshold, not n=29 geometry or a target image. Generated grid and stair patterns below are mathematical starts, not external reference coordinates.

1. The donor has four rotated copies of a seven-tile corner block. Add a central square and fit the seven representative squares with fourfold symmetry, or fourteen with twofold symmetry. Centers and bearings are free within the symmetry. Half of the seeds use the original donor or a half blend; the other half rematch donor orbits to two independently generated 6×6 vacancy-grid registrations. Both methods get identical inputs, three compression schedules, evaluation caps, and full-size refits. Exact symmetry is released for the final all-center LP.
2. **Separately registered continuation after the first result:** both methods receive identical starts from the best of **both** prior arms. Release all center symmetries, including the entrant; compare the same local exchanges, bank turns, shears and perturbations, with identical bearing pins if present. This is a continuation, not a fully independent replication of the first arm.
3. **Separately registered final topology check:** from the same donor plus entrant, rematch labels toward two opposing mathematical staircase banks with an intervening tilted lattice. Blend 90% toward the proposed positions. The same 112 seeds and caps in each arm did not transfer.

`overlap.cpp` uses identical wall penalties in both objectives. SAT minimizes squared positive minimum-axis penetration. Area uses polygon clipping for the true intersected area, area^1.5 as the penalty, and the portions of each square boundary inside the other for gradients. Both are nonsmooth at degenerate contacts. Independent directional finite differences on eight nondegenerate states per objective had maximum errors 1.82×10⁻⁹ (SAT) and 9.64×10⁻¹⁰ (area). A soft residual is **never** the gate: refit all 29 full-size squares and score saved CSV bytes through pinned v20 decimal, pandas round-trip, and pandas default routes. Same evaluation **caps** do not imply identical evaluation counts; `checks.json` reports actual counts.

### Witness and replay

`continue_best_0.csv` is the strongest witness; SHA-256 `ba00bc495abd22c76a074c6e7b5e30cbfe216d4d7afd2ece5f79f5b48a92db09`. All three routes returned side **5.974097883326066** and per-size score 0.10936212674704371. After subtracting centroids, a minimum-total-distance match of the 28 donor squares to the 28 non-entrant squares gives RMS displacement 0.572 unit, **24/28** moved ≥0.1 unit and **12/28** changed bearing by ≥2°. This did not merely translate the original donor and insert a square.

```sh
sh autoresearch/temp8/3body_1/cavity/recover29/run.sh submissions/submission_13.csv /tmp/g9-recover29 .
```

The shell rebuilds the native kernel locally; at most two single-threaded workers run at once. `registration.json`, `continuation_registration.json`, and `stairs_registration.json` identify each frozen batch. `arm_{0,1}.json.gz`, `continued_{0,1}.json.gz`, and `stair_{0,1}.json.gz` are per-start receipts; corresponding CSVs preserve both best methods at every stage. `check29.py` independently replays all six final CSVs, compares receipts to the pinned metric and computes donor movement. `checks.json` is the compact final result.

Independent replay compiled the native kernel, reproduced checks.json for all six witnesses, and measured the separate [held-out frozen insertion screen](../../strategy/heldout_insert_receipt.json).
