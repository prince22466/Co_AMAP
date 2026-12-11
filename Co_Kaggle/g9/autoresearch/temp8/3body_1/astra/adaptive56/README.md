# n=56: dynamic cross-section guards did not beat the matched control

**No score offer.** S13 fits 55 squares in 7.9457710075. Its 56-square incumbent is a grid fallback of 8. We attempted 56 in 7.98.

| Original legal 55-tile layout plus newcomer | Geometry-only ranking | Active cross-section ranking + gradient |
|---|---:|---:|
| Near top-right wall | **8.076202331** | 8.240759511 |
| Interior | **8.127507138** | 8.127633968 |

Every displayed 56-tile geometry was accepted by all three pinned v20 parser routes. Neither arm found a witness under its 7.98 or strict-sub-8 hard cap; figures are diagnostic refits using a larger cap. Nothing was submitted.

## Mechanism and calibration

The total horizontal or vertical length occupied by square chords on a common line cannot exceed the container side in a valid layout. We find the actual worst sections of each *current* layout, irrespective of how squares were grouped initially. Each square's chord profile is trapezoidal in the offset. The code checks the current endpoints, shoulders, centers and one-sided neighbors of discontinuities, then picks up to three separated peak locations per axis. This is floating-point diagnostic geometry, not an exact impossibility proof.

Before fitting n=56 we deliberately crowded three axis squares into one row of a four-square toy. Both arms moved the duplicated occupant toward the vacant row and recovered four legal squares with side **2.000001**; the final worst chord load was 2 in both axes. The active arm is **not** credited with a unique win for this control. As the negative control, two overlapping unit squares have worst load 2 in both directions inside a box of side 3, yet the pinned verifier rejects them. Satisfying the cross-section condition is not sufficient.

## Paired real test

Both starts add one complete unit square to the same S13 n=55 donor. A geometry-only scan of 53×53 possible positions at three newcomer angles picks two distinct low-collision placements separated by ≥0.94. No external coordinates. All centers and angles subsequently move. Every donor/newcomer angle initially more than 10° from axis stays within 5° of its start; remaining angles can range by 19°. Thus a tilt prior was retained rather than allowing all tiles to flatten (16–18 are ≥3° in the verified outputs).

Both arms run the same four rounds, proposal rules, scored moves, exact event scans, gradient work and optimization iteration caps. At each round, tiles crossing the worst current section are tested for discrete jumps of 0.29, 0.55 and 0.94 in either direction. The comparison arm sets the chord weight to zero, ranking the same allowed moves by pair penetration and boundary violations only. The active arm also scores the **new** global worst peaks after each prospective move and penalizes locally averaged chord overload during the continuous fit. The latter uses exact uniform averaging over ±0.08 via the chord CDF to avoid undefined gradients on near-axis edges. Probe locations are refreshed each round, retaining the previous round for one step. The hard refit after the four rounds is ordinary separation-face LP plus pinned v20, identical in both arms. Different paths can lead to different available moves; the two arms do not receive different (per-state) proposal parameters or extra search time.

The active arm took a large discrete jump in every round on both starts; the geometry-only arm chose none. So this is an actual intervention, not two copies of the same search. It did not help the verified score.

## Why peak load can mislead

A per-stage secondary audit integrates excess above 7.98 across each axis profile (piecewise affine, with one-sided limits), rather than recording only the highest line. On the final **unverified soft** interior layouts, active guarding reduced the sum of the two integrated excesses from **0.04549 to 0.03551**, yet raised the maximum instantaneous load from **8.8848 to 9.5180**. Its section width within 0.1 of this peak was only **0.000895**, versus **0.02390** in the control. On the wall start, the active arm worsened both integrated excess and the hard fit. These are geometric diagnostics, not the competition score; the summed two-axis integral is not the physical area of overlaps. Keep this as a veto/diagnostic unless a new search beats the matched geometric control under v20. Do not retry the same peak-weighted jumps.

## Replay

Set PYTHONPATH to the project’s pinned evaluator parent and existing seam, analytic, interlace, lattice, growth and strategy utility directories. Use OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1.

    python check.py
    python active.py gate
    python active.py 1 0
    python active.py 1 1

The check replays all four frozen legal CSVs through all three parsers, recomputes soft-profile integrals, and checks peaks against the separate strategy/chord_probe.py implementation. Final CSVs are x,y,angle_radians by tile ID. Source starts are provided so score reproduction does not require regenerating a pose library. Optional seed generation expects ../../s13.csv when run in the working source directory. Use a scratch copy when rerunning stages, which write local outputs.

Independent replay reproduced the two interior final sides and rechecked all four saved legal witnesses and soft diagnostics.
