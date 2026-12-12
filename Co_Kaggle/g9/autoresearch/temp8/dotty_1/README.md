# Temp 8: constructive geometry screen

**No score improvement found. Do not promote this branch as Submission 14.**

The three screens use only layouts already in the pinned Submission 13 file
(Git commit `3fa3e895ad8455941488c47c3871fe020c9eba64`, CSV SHA-256
`ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616`,
298,788 data rows). Replay from `Co_Kaggle/g9`:

```sh
python -m unittest autoresearch.temp8.dotty_1.test_geometry
python -m autoresearch.temp8.dotty_1.frame_screen submissions/submission_13.csv --out /tmp/g9-frame
python -m autoresearch.temp8.dotty_1.pair_screen submissions/submission_13.csv --out /tmp/g9-pair
python -m autoresearch.temp8.dotty_1.tile_screen submissions/submission_13.csv --out /tmp/g9-tile
```

| Method | Estimated winning sizes vs Submission 13 |
|---|---:|
| Single core with axis-aligned strip infill | 0 |
| Two side-by-side cores with right, upper and middle strip infill | 0 |
| Integer subdivision of scaled cores, with optional strip infill | 0 |

Screens use float bounding boxes, fixed placement patterns, and grid
fallback sides for omitted sizes. No claim is made about configurations
outside these families or improvements smaller than the screen tolerance.
The positive controls intentionally compare against a portfolio restricted
to sizes 20 and under; they do not represent gains on Submission 13.
The pinned v20 checker accepted the controls on original strings and
after a Python float64 round-trip. This does not establish Kaggle ingestion
parity or an official score.

The recorded local starting score is 22.077132078057. The target requires
a gain greater than 0.037132078057. Stop scaling these three constructions:
none beats the current baseline. A next search should focus on a new
topology that displaces a grid fallback substantially, rather than tiny
coordinate adjustments to existing layouts. The baseline and exact-file
verification lane remains separate.
