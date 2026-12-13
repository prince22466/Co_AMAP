# Finite rigid patch substitution

Can a low-density pocket in a strong incumbent accept an unrelated small historical layout while the rest of the incumbent remains fixed? Compared to rectangular-core combination, this method removes precisely the individual host squares hit by the irregular patch, including interior pockets, rather than deleting all squares in its bounding rectangle.

The pinned Submission 13 file supplies all source poses. For 114 stratified host counts from 39–370, test 11 available patch counts from 5–37 and their eight square symmetries. Rank a 0.47-pitch translation mesh with an AABB screen, keep six footprints, and perturb each by up to 0.13 per coordinate. Then evaluate every actual blocked square using the four separating axes with a 2e-8 outward collision guard.

425 independent corner-projection comparisons agree with the pair test. A planted 19-tile layout was expanded to a legal 21 in a side-5 box, passing all three v20 parser routes at side 5.0000000008 with serialization padding. On the real packings, **240,504 tested shifts produced no increase in count**. Only host 263 admitted a no-loss splice; the other 113 lost at least one tile. Not a continuous-translation exclusion, not a simultaneous-splice result, and not a score change.

Replay from `Co_Kaggle/g9`:
```sh
OPENBLAS_NUM_THREADS=1 python -m autoresearch.temp8.dotty_1.patch_splice.splice submissions/submission_13.csv splice_run
```
