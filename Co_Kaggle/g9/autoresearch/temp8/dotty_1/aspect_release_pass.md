# Temp 8: rectangular release into the n=318 target

The 17.9844 side target has modeled one-fallback headroom, but no witness. Generate legal 17×19 and 16×20 rectangular grids with five and two vacancies respectively. With all 318 centers and angles free, compare seven matched stages of direct fixed-square fitting, gradual aspect change, and early width release. This changes the bounding domain while retaining full-size tiles, not a crop, rigid frame, or insertion.

| Start | Best final squared residual, gradual aspect | Width first | Direct square target |
| --- | ---: | ---: | ---: |
| 17×19 | 0.650746 | 0.651267 | 0.649799 |
| 16×20 | 2.822630 | 2.826240 | 2.832937 |
| 18×18 reference | not run | not run | 0.000495 |

The 30 rectangular trials (210 stages) did not yield a locally feasible fixed-angle LP repair. Five matched 18×18 reference starts (35 stages) yielded LP repairs but none beat 18; best estimated side 18.00125608. Three four-tile aspect/width/direct controls passed pinned v20 below side 2.02. **No candidate or local score change.** The rectangular layouts started legally but retained harder contact patterns: don't schedule more starts along these same smooth aspect trajectories. A different topology should earn its compute on a smaller proven witness first.

From g9:
    
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. python -m autoresearch.temp8.dotty_1.aspect_release submissions/submission_13.csv /tmp/temp8-aspect
