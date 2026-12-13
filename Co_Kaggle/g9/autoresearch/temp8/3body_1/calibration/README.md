# Historical gain recovery with cross-donor grafts

This is a calibration, not a Submission 14 candidate. For n=28 and
106, mix opposing pieces of different S3 counts under eight alignment
families and three offsets. The overlap graph chooses compatible
portions; require support from both donors before selecting
low-violation starts. Compare against direct S3 refitting. S13 poses
are held out entirely; use only their side benchmarks.

| Target n | Finite graft matches | Retained starts | Best recovery, graft | Direct |
| --- | ---: | ---: | ---: | ---: |
| 28 | 1,296 | 4 | No shorter LP fit | 71.94% |
| 106 | 6,480 | 12 | 57.54% | 56.48% |

A recovery fraction is based on the worst side among all three
successful v20 parser routes. The qualification target was 90%;
neither case passed. The four n=28 drafts were all worse than the
direct control. Larger n=106 grafts occasionally improve the direct
S3 run but do not beat S13. The small mixed-donor pose fixture passes
v20 across parser modes; this confirms the graft/verification route,
not a new score.

No need to sample more offsets on these same donor splits without
a new geometry. Consider a separate contact-pattern hypothesis, or
an algorithm that produces the structure independently instead of
joining only a half-space from each existing shape.

```sh
dir=autoresearch/temp8/3body_1
export PYTHONPATH=.:"$dir/seam":"$dir/analytic":"$dir/interlace" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$dir/calibration/test_graft.py"
python "$dir/calibration/graft.py" submissions/submission_3.csv \
  "$dir/method/calibration_summary.json" /tmp/calibration-graft
```
