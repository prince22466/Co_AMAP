# Can a freely rearranged patch shorten an existing S13 packing?

**No gain at n=232.** All six attempts to replace the full eight-tile patch
inside a box one millionth shorter than S13 were numerically infeasible
within their finite models; none timed out. A looser run did change a real
contact and bearing. After removing numerical clearance, the best validated
side was **15.75953162355558**, still longer than S13's **15.75953162354020**
by about **1.54e−11**. All three pinned v20 routes accept both, and none ranks
the replacement first. No upload or submission offer.

## Experiment

1. **Select once.** On S13 n=232, 342, 371 and 421, fit a global fixed-bearing,
   original-face LP. Start candidate patches at separated, high-pressure tiles
   (positive non-overlap duals). Take the 8, 14 or 22 nearest by graph distance
   on the local center graph; each is connected. Temporarily remove that patch
   and optimize the remaining fixed-contact layout, letting all other center
   coordinates move up to ±0.075. This measures opportunity *under the modeled
   exterior*, not feasibility of replacing removed tiles. Rank 96 patches by
   `min(0.02, released-side room) / patch size`. The n=232 eight-tile patch won:
   **0.0015580** room only while those eight tiles were missing. The patch spans
   a flat top row and its 31° tilted interface; original indices in rank order:
   `33, 32, 34, 35, 29, 150, 20, 22`.
2. **Replace all eight; move all 232 centers.** Retain each original face for
   pairs outside the patch. Within/incident to the patch allow the mixed-
   integer model to select signed separating directions from possible tile
   normals; a chosen direction's supports depend on the selected orientation
   of *both* tiles. One-hot bearing selection couples those constraints to the
   walls. Each tile in an unlocked patch may independently choose its original
   bearing, or offsets `±δ` and `±δ/8`. Where necessary a cap keeps ten candidate
   directions per pair. This is not exhaustive in angles, displacements or
   contact graphs.
3. **Match inputs and isolate degrees of freedom.** Primary four-way comparison:
   original/free faces × original/free bearings, ±0.60 center-coordinate
   radius on the patch, ±0.075 elsewhere, δ=1.3° for free bearings. Two further
   joint arms test ±0.36 with δ=0.16°, and ±0.80 with δ=6°. Every arm uses
   target 15.75953062354 and hard clearance 1e−8. HiGHS status 2 in all six
   means numerical infeasibility of these finite models, **not an unrestricted
   packing proof**. The wider joint model had 588 binary variables; detailed
   counts, menus, solver times and limits appear in `transfer_patch.json`.
4. **Check the model can actually move.** Relax the allowed side to S13+0.00005
   with the narrow 0.16° menu. One bearing changed. The new configuration of
   tiles 20 and 35 violates their old separating face by 0.000704 unit and uses
   a face 0.16° away: real but small, not a radical rearrangement. Maximum
   center shifts were 0.004287 in the patch and 0.086181 outside (Euclidean;
   the outside ±0.075 limit is per coordinate). V20 accepted side
   15.75953176803911, about 1.45e−7 **longer** than S13. This is a geometric
   control, not a scored improvement.
5. **Is that only clearance?** Apply the same offset-coordinate LP refit to the
   unchanged source and to the changed-contact control. At 1e−10 clearance
   both give 15.75953162498512 on the decimal route. At 1e−12 the unchanged
   LP is numerically inconclusive, but its original source bytes validate at
   the reference side above. The changed-contact branch validates at
   15.75953162355558: still no gain. Final geometry and exact-byte comparison
   are in `final_refit_232.csv` and `summary.json`.

**Positive gate before transfer.** Five axis-aligned squares start in a 3×2
arrangement. In a box below side 3 they cannot all separate using original
horizontal/vertical faces: five centers cannot fit into four subboxes whose
width and height are both <1 without two sharing a subbox. Fixing either the
bearings or the old faces therefore fails the target. Giving the same start
both freedoms recovers side **2.7071067953** through all three v20 routes.
`fixture.json` records its required face changes, not just solver status.

## Reproduce / inspect

From the cloud `g9-temp8` checkout:

```sh
sh research_astra_solver/compact/run.sh s13.csv research_astra_solver/compact/replay local_replay
```

In the repo, pass the S13 CSV, an output directory, and `Co_Kaggle/g9` as
metric import root. `compact/` must stay next to the parent `cavity.py` and
`transfer.py` modules. One CPU worker; no external poses or network calls.

- `summary.json`: actual v20 side comparison, per parser, on saved final bytes.
- `selection.json`: all four source sizes and 96 removal screens.
- `fixture.json`, `transfer_patch.json`, `precision.json`: positive gate,
  primary trial and matched final-clearance outcomes respectively.
- `diagnostic_232_6.csv`, `final_refit_232.csv`: legal but **not better** than
  S13. `receipt.py` re-reads both original S13 group and final geometry for
  the reported comparison.
