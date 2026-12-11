# Mixed folding shapes reach the n=58 preflight, not the score

**No offer.** Against S13’s side 8, the matched final outcomes were **8.003555164 without deliberate line release** and **8.001313602 with it**. Both missed 7.98 and 8. This single paired follow-up retires the flat hinged-module strategy from this experiment; it does not exclude other n=58 packings.

**Gate 1, exact topology.** Seven S/Z tetrominoes and seven L/J tetrominoes, each formed from two independently hinged domino arms, plus one final domino occupy 58 cells. Neither type contains a 2×2 square core. Exhaustive placement generation (616 distinct placements) followed by a first-uncovered-cell search returned a 12-incidence witness in 13,741 search nodes. This is an existence witness, not a count of all witnesses. The six holes are (0,6), (2,3), (3,7), (4,2), (5,4), (6,5), one per touched row and column. Only x=1,7 and y=0,1 are full. The previous all-S/Z family provably required at least seven full lines. The witness file is a list of integer module types, pivots, quarter turns, and mirror signs.

**Gate 2, physical line release.** For a tile at angle a to a box axis, put c=abs(cos a), s=abs(sin a). A line within R=(c+s)/2−qcs of its center cuts a chord of length ≥q for 0<q≤1. We use q=0.9976, so eight such chords occupy ≥7.9808 in a common cross-section. Four original eight-tile groups were checked in their respective axes. We started the hinges at 22° of opening, balanced to set 56 tiles at ±11° and two at 0°. Both arms used identical bearings, initial geometry, separation-face choices, and bounded coordinate freedoms. For deliberate release only, a mixed-integer fit picked two extreme members per original line and required their chord intervals to miss by ≥0.008.

With the modules kept rigid at their chosen bends and those intermodule separating faces fixed, neither hard placement model found a feasible solution. Allowing individual centers to move while retaining bearings gave two valid, already-verified *inputs* to downstream compression:

| 58-tile starting geometry | Old groups still locked | Maximum global interval depth x/y | v20 side |
|---|---:|---:|---:|
| No deliberate release | 4 / 4 | 8 / 8 | 8.834481120 |
| Deliberate release | 0 / 4 | 8 / 7 | 9.135879005 |

The prepared challenge seed **physically** spreads the four old groups normally by 0.80673, 0.80673, 0.89295 and 0.82390. Their q-chord intervals are separated by gaps of at least 0.008. The eight-second release MIP returned a feasible incumbent, not a proof of optimality. The pose witnesses themselves pass the pinned v20 metric on all three parser routes.

**What moved the obstruction:** despite breaking all four historical locks, seven tiles originally in the x=0 column plus the tile originally at (1,6) now form another eight-tile cross-section. In the fixed input coordinates, this new group has common q-chords over x≈0.66652–0.98558. The eighth tile effectively replaces the missing row-6 member of column 0. It is not any of the four sets targeted by the release. This same eight-tile membership exists in the no-release arm too; we do not claim deliberate release caused it. Checking only the starting row assignments would miss the failure; scan *all* currently overlapping chord intervals.

**One matched downstream compression, then stop.** Identical all-center/all-bearing optimizers compressed each prepared input to 8.26, then 7.98, followed by hard separation-face LP attempts at 7.98, just below 8, and a larger diagnostic cap. Neither strict-cap LP returned a witness. Both diagnostic fits passed all three parser routes. Compression re-locked all four original groups in both layouts and left 2 / 0 tiles at ≥3° (no-release / release), while the known target needs at least 13 tilted tiles. The released start's slightly smaller final side is neither an S13 gain nor proof that the approach works. Frozen input, output and complete receipts are provided. No external tile coordinates or competition upload.

## Replay

Set PYTHONPATH to the project’s pinned evaluator parent and existing seam, analytic, interlace, lattice and growth utility directories. Use OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1.

    g++ -O3 -std=c++17 seed.cpp -o /tmp/mixed58 && /tmp/mixed58 37
    python check.py

For the optional geometric replay, copy this directory to a scratch location first. Run python compress.py against the two frozen pose CSVs. The separate python run.py regenerates initial hard fits: its wall-clock-bounded release MIP can return a different incumbent depending on compute load; immutable witnesses, not a rerun’s specific timing, are authoritative. All pose CSVs are x,y,angle_radians by tile ID.

Independent replay matched seed.json, checked all four immutable poses and reproduced both downstream compression sides. A separate [cross-section probe](../../strategy/chord_probe.py) checked all 559 S13 groups and showed the released seed has a peak axis load of 8.228461 despite breaking all four old groups. This is a numerical diagnostic, not a legality certificate.
