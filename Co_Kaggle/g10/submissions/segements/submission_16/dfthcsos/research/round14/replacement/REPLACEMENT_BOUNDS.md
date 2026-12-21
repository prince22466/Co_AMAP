# How much of the compact fit must move?

This is a fixed FeMoCo molecular chemistry diagnostic, not an official score.
Inputs are the matched frozen and released archives from [R13](../../round13/sixbit/SIXTH_BIT_UNLOCK.md); the digests and raw numbers are in [the receipt](replacement-receipt.json). Physics and the metric are unchanged.

| Exact word archive | Current E2 | Optimistic fixed-orbital-union floor | Minimum new independent pair directions if all old orbital rows may be retained and freely reweighted |
|---|---:|---:|---:|
| Frozen sixth bit | 3.096464425 Ha | 1.463931013 Ha | 242 |
| Released sixth bit | 2.936465922 Ha | 1.380323143 Ha | 240 |

The union relaxation permits arbitrary mixing across groups and removes the positive-semidefinite and channel restrictions. For the appended-direction bound, let P project off the old pair-feature span. For any approximation from the enlarged span, its product on the left by P has rank at most the number of new directions; the singular tail of P times the fixed target is a lower bound. The thin QR deliberately keeps any numerically redundant columns, favoring the relaxation.

A separate signed-spectrum bound permits arbitrary replacement geometry, but keeps all untouched group matrices fixed. Replacing k groups at C12 makes a correction A−B, with A and B PSD of rank at most 12k each. The correction therefore has at most 12k positive and 12k negative eigenvalues. The least possible Frobenius residual in this relaxation drops the first 12k eigenvalues on each side, ranked by absolute magnitude. For the released fit, the 20 mHa threshold first permits 262 directions per sign, so **at least 22 of 27 groups must change** if the other groups are untouched. Even an arbitrary replacement of 20 groups leaves a relaxed lower bound of 27.410 mHa. This does not preclude a sequence of local updates that eventually changes almost all groups, nor does it bound a fresh joint fit.

The sixth bit helps, but both tests argue against treating a fixed dictionary or a small subset of groups as the final architecture. Prioritize a new joint orbital initialization or coordinated changes across most groups.

From the segment directory, with the same project dependencies and official FCIDUMP available as for R13:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/research/round3/fit:$PWD/../../../../competition_material/google-verifiable-quantum-circuit-compilation:$PYTHONPATH"
python research/round14/replacement/test_necessary_replacement.py
python research/round14/replacement/necessary_replacement.py \
  ../../submission_14/dfthcsos/submission.npz replacement-receipt.json \
  path/to/weights.npz path/to/released.npz
```

The signed diagonal oracle passed.
