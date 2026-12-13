# Pressure-ranked angle updates at n=242

No valid layout below 16. The fixed-angle face-switch models were
infeasible, so linearize each current contact in x, y and angle, and
allow angle changes only for 12 or 48 tiles. Rank tile choices by the
dual pressure of a common-slack LP times local angle derivative, and
compare to random angle selection and to fixed-angle updates. Accept
movement only if it reduces the true maximum geometric violation.
A second pass damps the angle update separately from the centers.

| Update mode | Full-step best maximum violation | Damped best maximum violation |
| --- | ---: | ---: |
| Fixed angles | 0.000001249 | 0.000001214 |
| Random angles | 0.000008779 | 0.000001688 |
| Pressure-ranked angles | 0.000001718 | 0.000001737 |

All best values occurred near the sub-16 wall. Across 60 runs, every
strict fixed-orientation handoff failed below 16. Damping recovers
soft descent but the best true residual still comes from fixed angles.
This is evidence against more local refinements of these starts,
not a bound for unrestricted packing. The two-tile repair and exact
separating-axis equivalence controls pass.

Next redirect compute to a candidate whose verified score could improve
regardless of the hypothetical high-count breakthrough, or to a
different complete topology. No further angle schedules on the same
242 layouts without a concrete reason.

```sh
dir=autoresearch/temp8/3body_1
export PYTHONPATH=.:"$dir/seam":"$dir/interlace" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$dir/faces/test_tangent.py"
python "$dir/faces/tangent.py" submissions/submission_13.csv \
  "$dir/interlace/weighted_anchors.jsonl" /tmp/tangent.jsonl
python "$dir/faces/tangent.py" submissions/submission_13.csv \
  "$dir/interlace/weighted_anchors.jsonl" /tmp/tangent-damped.jsonl --damped
```
