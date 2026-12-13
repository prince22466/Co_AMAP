# Grow missing tiles into a sub-13 layout

No valid n=163 packing below 13. Start with S13 n=155 or n=157. Add
eight or six smaller entrants at sampled gaps, then enlarge those
entrants together through staged sizes to exactly one. Center and
angle repair at every stage moves both the new tiles and the donor.
Compare to the same number of relaxations on a 13×13 vacancy-grid
control with all tiles already full size.

| Start for 163 tiles | Trials | Best max violation at 12.99 | Best max violation at 12.9997 |
| --- | ---: | ---: | ---: |
| 155 + eight growing entrants | 12 | 0.08021 | 0.08547 |
| 157 + six growing entrants | 12 | 0.07410 | 0.05812 |
| 163 full-size grid tiles with six vacancies | 6 | 0.00155 | 0.00004875 |

Max violation is the larger of remaining pair overlap and wall
excess at the last stage, not a score. The best donor trial already
had substantial overlap by unit side 0.84, and no trial produced a
strict fixed-angle LP fit below 13. The small test grows a fourth
tile to unit side and passes all three v20 parser routes after hard
refit. Unit-size overlap agrees with the existing SAT function.

Do not scale staged growth of this set of donors. The tested entrant
sites disperse local voids but do not change the large-scale contact
structure enough to fit six extra tiles. Follow up with a different
topology at sub-13 rather than more growth schedules; 163 at side
12.99 remains a hypothetical seed in the joint projection.

```sh
dir=autoresearch/temp8/3body_1
export PYTHONPATH=.:"$dir/seam":"$dir/analytic" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$dir/growth/test_staged.py"
python "$dir/growth/staged.py" submissions/submission_13.csv /tmp/staged-163.json
```
