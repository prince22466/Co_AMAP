# n=43: a non-greedy mixed-angle chain test

**No score gain.** Against a target of 43 in side 6.98, four coupled chain phases produced 32, 32, 32 and 33 legal unit squares. S13 already packs 41 in 6.9266930945; S13’s n=43 record uses the side-7 fallback. The best new count (33) needed side 6.8518590398, worse even than the ordinary n=33 fallback of 6. All four outputs passed the pinned-v20 decimal, round-trip and default parser routes. We stopped after one bounded sweep. No offer or submission.

| Joint phase | Achieved count | Negative / axis / positive bearings | Exact-side replay (rounded) | Time-limit solver upper bound |
|---:|---:|---|---:|---:|
| 0 | 32 | 9 / 11 / 12 | 6.938038 | 43 |
| 1 | 32 | 15 / 12 / 5 | 6.683289 | 42 |
| 2 | 32 | 11 / 11 / 10 | 6.884167 | 42 |
| 3 | 33 | 14 / 12 / 7 | 6.851859 | 42 |

These are floating-point optimization bounds for the stated marker windows/angles only. Every real solve reached its 25 s limit, so no optimal packing or general infeasibility is claimed. In particular phase 0 did not even give a numerical exclusion of 43 among its marks.

**Construction.** Seven short tracks of lengths 6, 6, 6, 7, 6, 6, 6 carry prescribed words of horizontal, positive, and negative bearings. The nonzero magnitude is atan(1/2), approximately 26.565°. Different tracks change sign at different columns; two shared switches flip separated subchains. Enumerating all four joint switch settings permits broken staggered interfaces. For each adjacent pair, the nominal subchain advances along its mean tangent just far enough for that pair to separate. Center each track, provide each marked site a ±0.67 box in both coordinates, and intersect with the walls. Never import any S13 or public packing coordinates.

Inside that family, integer occupancy, continuous centers and alternative separating axes between nearby tiles are optimized together. Selected tiles do not stay on the nominal centerline, and are not restricted to one connected patch or two straight regions. The final LP fixes the chosen separation faces and refits centers before replay. A generic unit lattice translation in the box has only 36 sites and each axis-aligned unit tile contains one distinct site; a successful layout therefore needs at least seven non-axis tiles. This particular full 43-mark layout is much more restrictive: it **requires 27 tilted tiles**. The poor result is evidence against scaling these marked words, not against other less-tilted designs.

**Positive control, no optimized coordinates.** The analytic reference has two neighboring five-tile pockets in a rectangle, with four axis corners per pocket and two opposite tilted inner tiles. For bearing a, each pocket can fit inside a square of side 2+1/(cos(a)+sin(a))+0.006. We give the solver only the outer rectangle and three marked words (four axis marks, two counter-tilted marks, four axis marks), deriving broad windows by uniformly dividing each row. Neither the optimized centers nor the contact graph are supplied. It recovers 10/10 marks, accepted on all three v20 parser routes at 5.4847231932 bounding-square side and inside the 5.502712 × 2.751356 rectangle. This validates joint mixed-phase placement, not n=43 performance.

**Replay.** Use NumPy, SciPy (measured with 1.17.0), and put `Co_Kaggle/g9` and this draft’s `3body_1/seam` directory on PYTHONPATH. Set OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1. The script writes diagnostics and coordinates to the working directory. Reproduce the control and four phases with:

    python /path/to/kink.py control 0 15
    for phase in 0 1 2 3; do python /path/to/kink.py target "$phase" 25; done

The receipt contains the exact words, results and three parser routes for every run. Only the small control coordinates are supplied as a reference. Time-limited optimizer outputs may vary on other computers.
