# Temp 8: bend full rows into chevrons at n=138

Test the newly shortlisted 11.990 target without using archive poses. Ten starts bend the two halves of each row around a movable apex, alternating shoulder orientation across some rows and choosing six vacancies near those joins. Matched arms use identical starts, contact objectives, and four shrinking box sizes. One retains selected angles for the first two stages; the other releases all angles immediately.

The held arm retained a median RMS angle of 0.04251 radians after the second stage, versus 0.00251 radians in the free control. One release step reduced it to 0.00355. Final median squared violation was slightly worse than immediate release (0.00021256 vs 0.00021036). The closest hard-LP spans were 12.00002842 vs 12.00024923, both strictly above the grid. The pinned v20 five-tile control passed. **No candidate or local score change.** Delaying release did not preserve the intended contact structure; don't scale this chevron start or the same angle constraints.

From g9:
    
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. python -m autoresearch.temp8.dotty_1.chevron_seed submissions/submission_13.csv /tmp/chevron138
