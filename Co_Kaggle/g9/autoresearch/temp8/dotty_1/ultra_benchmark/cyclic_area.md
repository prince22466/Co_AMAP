# Cyclic box area, with or without area-preserving tile deformation

**Result: no improvement over S13; do not scale.** At n=56, S13 has no coordinates; the fallback side is 8. Every one of 40 experimental layouts passed all three pinned local v20 parser routes after restoring exact unit squares, and none beat 8.

| Arm | Best exact certificate (worst of three routes) | Median certified side | Wins vs same-start square arm by >1e-8 |
|---|---:|---:|---:|
| Equal-width square, rigid tiles | 8.000000140016676 | 8.0001033850 | reference |
| Alternating box aspect, rigid tiles | 8.000000140009162 | 8.0001582283 | 4/10 |
| Equal-width square, temporary rectangular tiles | 8.000000140012647 | 8.0000552204 | 5/10 |
| Both | 8.000000140006040 | 8.0000346617 | 3/10 |

The best certificates differ by much less than the 2e-8 optimization clearance. No score gain or submission.

## Search and distinction from n=318

The earlier n=318 experiment moved monotonically toward a prescribed fixed-size square, always with rigid squares. Here the aspect ratio changes sign three times in the nonzero stages. Model width and height independently with a log geometric-mean decision variable, (W=\exp(z+r/2), H=\exp(z-r/2)). The prescribed aspect schedule sets (r); the optimizer trades off smaller area (\exp(2z)) and squared overlap under the same area band across arms. This is a soft continuation, not a proof of minimum rectangular area; some intermediate states overlap. Ten matched starts alternate between rectangular 7×8 grids and eight-site deletions from 8×8. All centers and bearings move. The two deformation arms use coherent stretches ((\exp(s),\exp(-s))), so each individual tile always has area one. A finite-difference Jacobian test passes at 1.38e-8; the unperturbed loss/gradient matches the original SAT solver. The final two rounds restore all unit-square tile shapes and square container geometry. LP or uniform fixed-angle repair then yields release candidates.

Final graphs changed substantially (median 69.0, 73.5, 70.5 and 66.5 changed near-contact edges respectively, after minimum-motion relabeling); this is not evidence that the final packings are shorter.

## Known recoveries (chosen for staging, not proof of transfer)

The analytic n=5 target was 2.715; no reference poses were supplied. At first, none of 7 hard near-row starts passed, and the gate stopped n=56. A clearly labeled warm stage then provides a displaced center site and four rough flanks, not the optimum coordinates. This passes in 1/4 square-only starts (best 2.7071068146039146) and 2/4 shape-only (best 2.707373620815431); the two arms switching box axes pass in 0/4. The retained harder results and matched production results argue against extending the cyclic box path.

## Reproduce

From repository `Co_Kaggle/g9`:
```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -Wignore -m autoresearch.temp8.dotty_1.ultra_benchmark.cyclic_area \
  submissions/submission_13.csv cyclic_area
```

Source `cyclic_area.py`. `cyclic_area/receipt.json` contains per-stage area, overlap, final topology and exact v20 results. The local CSVs are controls and best certificates per arm; they are not offers. No external solution coordinates or Kaggle action.
