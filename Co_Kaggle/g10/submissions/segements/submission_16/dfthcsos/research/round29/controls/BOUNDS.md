# R29 structural bounds on the new geometries

Replay the R28 multi-cut PSD dual witness and extension quota on the newly
decoded FeMoCo orbitals. Use the actual candidate tree; the script asserts
word-decoded rays equal the stored physical arrays. These are numerical
lower bounds on *fixed geometry*, not impossibility results for training.

| Chart | Unrestricted union floor (Ha) | Combined group-cut floor (Ha) | Minimum ideal extension directions |
|---|---:|---:|---:|
| R28 B69 | 0.037332905 | 0.059911762 | 59 |
| R29 metric | 0.033668561 | 0.054319342 | 50 |
| R29 four-group cohort | 0.032903342 | 0.052067549 | 45 |

In the latest chart a fixed-group model cannot fit certain within-union
interactions as well as being unable to reach outside the current union.
An extension by 44 arbitrary directions retains a **0.020012606 Ha**
lower bound even with the incumbent geometry left intact. Hence changing
only a handful of physical directions is insufficient even when allowed
to retain the old rows. This does not rule out a large coordinated move,
new group structure, or joint redesign of the basis.

For reproducibility use R28 `multicut.py` and R27 `extension_quota.py`
on the R29 raw metric and cohort archives shown by the profile lane, with
original S14 packed target. The same known-answer fixtures run inside
both scripts.

[Metric multi-cut](metric-multicut.json) · [Metric quota](metric-quota.json) ·
[Cohort multi-cut](cohort-multicut.json) · [Cohort quota](cohort-quota.json).
