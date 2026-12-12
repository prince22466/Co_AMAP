# Discrete face changes on near-feasible n=242 starts

**No score improvement.** Reconstruct three of the leading full-count
starts from the weighted donor screen. Hold tile angles fixed but let
centers move. For a selected contact, let the MILP choose between its
current separating axis and any nonparallel alternative reachable
within the center trust region. Axes less than 15 degrees apart are
treated as the same choice. Otherwise keep the starting separating
face. All chosen faces are hard constraints with numerical clearance.

Compared plain ranking by axis-gap change to a second ranking by
dual weights of the common-slack LP. Each ran three starts × two boxes
(15.99975 and 15.99999) × three center trust radii (0.20, 0.43, 0.70)
× three switch budgets (0, 12, 30). All **108** finite models were
reported infeasible; none hit a time limit or returned a candidate.
This is not a packing lower bound: most contact choices and all
angles remain fixed.

The face choice solver passes a positive two-tile case through exact
v20 including both re-saves and rejects an impossible 1.9-wide fixed
angle two-tile test. A gain would reach the three-parser gate, but none
did. Avoid taking more MIP time on the same restricted contacts; use a
different seed or a different choice of contact topology and angle.

```sh
dir=autoresearch/temp8/3body_1
export PYTHONPATH=.:"$dir/seam":"$dir/interlace" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$dir/faces/test_switch.py"
python "$dir/faces/switch.py" submissions/submission_13.csv \
  "$dir/interlace/weighted_anchors.jsonl" /tmp/faces.jsonl
python "$dir/faces/switch.py" submissions/submission_13.csv \
  "$dir/interlace/weighted_anchors.jsonl" /tmp/faces-pressure.jsonl --pressure
```
