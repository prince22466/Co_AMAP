# Temp 8: continuous interlocking of two rigid donors

Unlike side-by-side rectangles, this screen allows the two occupied bounding boxes to overlap. For fixed bearings and optional reflection, form each forbidden relative translation as a square-pair Minkowski obstacle. Subtract the union in batches, stopping when no translation remains. This checks all translations at the sampled bearings, with explicit clearance and floating-point overlay. Passes do not count as candidates until checked against pinned v20 and the untouched incumbent.

**80 donor pairs from 19960 eligible ranked pairs**, with 16 fixed transforms each. Of 1,280 proposals, **1,212** passed the separate box checks and reached the overlay (with 14,092,384 prefiltered pair obstacles before early exits). None left a feasible translation. No valid new score. A positive control fitting two diagonal donor fragments with overlapping bounding boxes verified at side 3.01; an overfull control was correctly rejected using both the batch and unbatched overlay. The unbatched 300-pair run was stopped before completion and is not included in the counts.

This is evidence against the selected rigid interlocks, not continuous bearings or deformable seams. Do not scale this pairing rule. A next test should allow the smaller bodies to change relative geometry, or use a score-relevant independent generator with a validation control.

From g9 with GEOS C ABI:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. python -m autoresearch.temp8.dotty_1.interlock_overlay submissions/submission_13.csv /tmp/temp8-interlock
