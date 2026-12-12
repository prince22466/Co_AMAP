# n212: shared registration of nonrectangular rigid modules

**No n212 or score offer.** [Fang's gluing result](https://squaremath.org/result/t-163.html) supplied only the idea of independent material pieces, and does not construct n212. The [n212 case record](https://squaremath.org/cases/212.html) lists the side-15 grid. No outside packing poses were loaded.

## Model and result

Partition the owned n211 layout in 18 deterministic corrugated, oblique, or orientation-sensitive ways. The material really interleaves: each partition has 4–16 pairs of overlapping rectangular bounding envelopes. The modules keep their exact shapes and translate independently within world x/y guards ±.25 or ±.50. No bounding rectangle is used as a tile obstacle.

For each module pair, subtract the union of true tile-pair Minkowski interference polygons from the relative translation box. Take convex support cuts of **all** surviving components and impose them jointly on module translations. Two rounds of these LP cuts contract the individual shift envelopes. Old squares contain guaranteed material in every allowed shift, giving a necessary entrance aperture for each of 40 complete angle bins. For seven selected partitions, also allow each module to rotate independently about its centroid within ±.15° or ±.30°. The old square contains its footprint eroded by its maximum vertex motion bound, and the walls are relaxed outward by that same bound.

At both side **14.99995** and **15**, each of the 36 shift models and 14 selected continuous-spin models excludes even one arbitrary-bearing entrant. The larger box contains any centered strictly smaller box with the same labels and motion guards. No inference is made for different partitions, internally changing modules, or rotations outside the guards. Shift-only model contractions reach at most .00628 per coordinate; the spin uncertainty admits up to .13097 translation in the outer relaxation.

The planted interleaved offset-comb control has no room with frozen modules but its true whole-unit SAT MILP freely reregisters them and packs nine at **3.4599992**. The padded owned n211 control remains valid at **14.993551375493153**, slightly worse than S13. Both physical witnesses pass all four parser routes. An independent direct SAT quadtree, using simpler guarded rectangle footprints and the same contracted motion bounds, closes 50 size-15 models ×40 angle bins, visiting **889,948 cells**. These are guarded numeric checks, not exact rational interval arithmetic. This independent check validates the entrant coverage, not a second derivation of the module LP cuts.

## Replay

From the G9 project root with the pinned S13/v20 files:

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    R=/tmp/n212-glue
    python -m autoresearch.temp8.dotty_1.ultra_212_glue.glue "$R/run"
    python -m autoresearch.temp8.dotty_1.ultra_212_glue.spin "$R/run" "$R/spin"
    python -m autoresearch.temp8.dotty_1.ultra_212_glue.glue "$R/grid_box" --width 15
    python -m autoresearch.temp8.dotty_1.ultra_212_glue.spin "$R/grid_box" "$R/grid_spin"
    python -m autoresearch.temp8.dotty_1.ultra_212_glue.audit "$R"

Dependencies: C++17 compiler for the audit, NumPy, SciPy/HiGHS, pandas, GEOS C, shared SAT and aperture utilities. Reports and CSVs are the evidence; `cover_input.dat` and its executable are scratch.

Large JSON reports are archived as `*.json.gz`; decompress with `gzip -dk` or regenerate with the replay commands.
