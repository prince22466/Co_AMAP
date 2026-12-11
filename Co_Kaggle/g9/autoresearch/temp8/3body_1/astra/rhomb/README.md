# Repacking the unoccupied rhombi in a four-track loom

**Four unused-rhombus units can be added around the eight existing square faces, but changing the crossing order did not improve the best clipped count over fixed order.** On sixteen paired clip tests changing order won 2, tied 2, and lost 12. Best was 8 vs 8 inside a 3.95-square; even a 3×3 upright grid holds nine there. No production or real target was run.

We reuse the Solver lane's exact tiny braid control: the two three-wire crossing words put the square face at different positions in the same 12/5-area host. Its original receipt hash and control records are in inherited_hex.json. We do not present this as a new braid construction. The new physical control uses four congruent 4/5-area rhombi (edges (1,0) and (3/5,4/5)); each individually lacks the area for a unit, but their 2×2 parallelogram union contains a literal centered axis unit with positive clearance to every host edge, checked by integer determinants.

**Material vs combinatorics.** The finite benchmark takes two wires in each of (1,0), (4/5,3/5), (0,1), and (−3/5,4/5). Every adjacent ordered crossing sweeps a parallelogram; the independently checked 24 faces are all contained in the common octagonal host, have pairwise disjoint interiors, and their exact areas sum to its area. Eight original faces are unit squares and never move or get deleted within a choice of word. New unit candidates have one of the two square bearings and centers on a 0.1-spaced fixed coordinate grid. A recovered unit must be inside the host, interior-disjoint from every original square (including any outside the selected window), and intersect the interiors of only 2–4 connected non-square faces sharing edges. Exact integer SAT/host determinants verify each unit and pair. Therefore an extra is wholly supported by the union of closed slack faces, not a counted void area or a pairwise relaxation. The exact initial touching arrangement is dilated by 1.0000003 on centers for separate stable CSV checks; the units themselves never shrink, and the padding is not used to establish the original rational window containment.

**Matched comparison.** Sixteen seeds, same finite candidate positions/bearings and twenty-five 3.95 windows per seed, plus the same whole-host 4.8 witness. Fixed keeps the same lexicographic braid across seeds and changes material candidate priority; variable chooses a different reduced word per seeded test and uses the same priority-generation rule. Exact geometry filtering leaves different numbers of feasible poses (149 for fixed, 6–149 for varying words). These are ablations at equal candidate/window budgets, not a proof of maximum material over arbitrary order, pose, or phase. Both arms reserve the eight existing faces before optimizing *any* recovery. Squares outside each individual window are not credited in the clipped count.

| | Fixed order | Varying order |
|---|---:|---:|
| Best clipped, square faces only | 5 | 6 |
| Best clipped, with recovered units | 8 | 8 |
| Best whole host, with recovered units | 12 | 12 |
| Exact v20 side used by first winning n8 clip | 3.900000810 | 3.800000780 |
| Exact v20 side used by first winning n12 whole host | 4.800001080 | 4.800001140 |

All four retained CSVs pass all three parser routes. For their own n8/n12 S13 uses 3/4 respectively. These are first maximizers by count, not minimized widths or an offer. No n306 or n313 poses inspected here. The finite benchmark failed transfer and is closed.

Replay: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=../../../local_replay python replay.py ../../../s13.csv` from this folder. This regenerates the entire finite word/candidate/window search (~8 s here), checks independent signed projections for every selected square and all originals in both winning windows per run, checks the frozen book and four parser receipts. To remake book/CSVs in a scratch copy, run material.py >book.json, then replay.py PATH_TO_S13 --generate.
