# n318 first real-count checkpoint

**No score gain.** Keep n318 as the only active campaign count. Do not
repeat these frozen families without a new reason.

| Mechanism | Replayed result at the real scale | Decision |
|---|---|---|
| Owned n307/n308 seams, added 11/10 entrants as a cohort | All 16 full runs missed side 18; best exact 22.25763504 vs 22.38881503 without the seam field. Four best raw geometries at both widths did not retain even 304 after the prescribed up-to-14 removals. | Close the tested wound mechanism; no conclusion about larger topology replacement. |
| Frozen donor entry | At 17.9844 one entrant can have side at most 0.769512 with fixed n307 and 0.721993 with fixed n308. Even allowing ±0.03 center component and ±0.022 radian donor motion gives ceilings 0.860461 and 0.765172 under the inset relaxation. | Single full-unit addition is obstructed in these particular neighborhoods. |
| Fixed coherent donor-free cores | All 150 cores per width fail the guarded upper screen; best literal partial count 268. Adaptive strike-cut model over arbitrary subsets of a 541-pose dual rack gives numerical integer upper ≤316 at both widths after one refinement. | Close these frozen banks, not arbitrary bearings/positions. |
| Reverse crop from larger owned layouts | Scanned 29 S13 donors in 325–370 and 30 rigid bearings per donor. At each bearing computed maximum over all rectangular offsets; best literal counts 306 at 17.9844 and 307 at 17.99995. | No n318 and no same-count improvement; fixed crop not retained. |

All quoted lower-count or loose 318 witnesses are diagnostic, not
offers. In particular, a relaxed upper count of 316 is not a packing
of 316. The crop reads only owned S13 donor groups; the new n318 file
does not exist. The primary numerical lane did not use n318 target
poses. No third-party poses, baseline edits, or upload.

## Steering the next tranche

The fixed-angle chord budget requires at least 12.2652 credit at
17.9844. Existing n307 angles have only about 11.289 under a
candidate-favorable bound. With those angles frozen, upright entrants
can't work; at least six entrants would need nonzero credit even if
each were assigned the maximum 45-degree credit. The n308 bearings
alone survive this one necessary test, but the center neighborhoods
do not admit even one whole new tile. Direction to pursue: generate
several genuinely new tilted regions or replace whole strips before
attempting unit insertion. Let a generous capacity model screen a
labeled architecture before any longer fit. Don't scale unless the
model leaves 318 possible and an independent physical witness
advances count or width over an owned donor. If no such n318 mechanism
survives the next checkpoint, consider n190 rather than reopening
these same local families.

## Independent replay

Use `Co_Kaggle/g9` with OpenBLAS/OMP threads set to one:
```sh
D=autoresearch.temp8.dotty_1
S=submissions/submission_13.csv
python -m "$D.n318_campaign.donor_bearing_screen" "$S"
python -m "$D.n318_campaign.donor_crop" "$S" crop_replay
python -m "$D.target318.seam_growth" "$S" seam_replay
python -m "$D.target318.witness_audit" seam_replay
python -m "$D.target318.entrant_net" "$S" net_replay
python -m "$D.ultra_318.strike" strike_replay
python -m "$D.ultra_318.cut_bank" cut_bank_replay
```

The crop solver is exact for event positions of its guarded rectangles
at the sampled orientations, with a separate direct vertex test and
14 independent matrix-count cases; it doesn't bound untested bearings
or moving tiles. The cut-bank model uses guarded chord and shared
marker capacity constraints with SciPy/HiGHS, not a proof over all
tilt configurations. See the per-lane receipts for solver status.
