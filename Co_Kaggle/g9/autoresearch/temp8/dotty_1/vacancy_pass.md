# Vacancy-grid relaxation (n=250, 283)

Thirty deterministic runs used five different six-vacancy patterns in a square grid, with all tile centers and angles free to move. The trial minimized overlap and wall violations at sides 15.9827 and 16.9838. It then tried uniform center expansion and minimum-side, fixed-angle separating-axis LP repair around each outcome. These are bounded searches, not lower bounds.

| n | Grid side | Target side | Best peak residual | Best fixed-axis repaired side |
|---:|---:|---:|---:|---:|
| 250 | 16 | 15.9827 | 0.00183950 | 16.00170883367 |
| 283 | 17 | 16.9838 | 0.00164382 | 17.00137329901 |

No candidate beat the grid. The repaired sides are solver estimates, not v20 scores. The n=5 jitter control passed pinned v20 and a binary64 round trip at 2.7145213253; the directional derivative error was 3.34e-11. Separately, a two-tile overlap control repaired to v20-accepted side 2.0000000200. This rules out simply increasing the random starts on these five vacancy patterns as the next search; it does not rule out tilted configurations. No change to a submitted score.

Run from Co_Kaggle/g9 with SciPy 1.17.0, NumPy 2.3.5 and the existing verifier dependencies:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. \
  python autoresearch/temp8/dotty_1/vacancy_relax.py submissions/submission_13.csv /tmp/temp8-vacancies
```

[Per-run receipt](vacancy_receipt.json). Baseline CSV SHA-256 `ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616`.
