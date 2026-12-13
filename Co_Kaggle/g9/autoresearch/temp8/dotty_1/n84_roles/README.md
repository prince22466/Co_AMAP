# n84 warm hard bearing-role change: physically retained, no improvement

**No score gain.** This final, distinct checkpoint starts from the actual byte-pinned S13 n84 incumbent **9.697934799014926** (47 upright, 37 tilted). It never reads n83 poses and does not add a square. The material checkpoint is **9.692934799014920**.

Use the actual two wall/band interfaces centered on upright labels **41** (bottom) and **67** (right). Shift the selected true square by pivoting around one of its existing corners, and enforce its new folded bearing to remain at least **.22 rad (12.6°)** in the entire bounded continuation. Test each side alone and both simultaneously. The matched decoy uses the same discrete corner pivots, signs and hard bearing-role changes on nearby same-wall upright labels **39/58** without the old tilted neighbors. The untouched-role comparison enforces all previous upright bearings remain near axis and all previous tilted material remains tilted. All arms use the same physical true-square loss, matched wall continuation, and integrated exact slab-chord regularizer. Geometry is allowed to give only within the guarded preflight; a full release would still preserve the nominated permanent role changes.

Before any free polish, the same hard precursor gate requires true max pair penetration **≤.006**, max wall penetration **≤.002**, and explicit complete polygon chord maxima on both axes at most **target+.003**. No branch met all three. No fully free polish ran. For example, the best single treatment's raw pair peak .00569 passed the overlap limit, but wall .00537 and the full chord check did not. The unchanged-role control passed pair/wall limits but failed raw pointwise chords too: overlapping soft poses can generate narrow large summed chord peaks, so these raw diagnostics are a conservative gate and not lower bounds on legal widths. The separately legalized true best widths also fail, regardless of that raw gate.

| Prompted change | Exact treatment | Exact matched decoy | Exact unchanged-role |
|---|---:|---:|---:|
| 41 | 9.739583463075919 | 9.777787010765715 | 9.697936083606395 |
| 67 | 9.747723454220097 | 9.776751604448183 | 9.697936083606395 |
| 41 and 67 | 9.751811078586817 | 9.846422283587168 | 9.697936083606395 |

All six switch witnesses permanently retain their role changes at actual folded .22 rad: 38 tilted for one conversion, 39 for two, no previously tilted square reverted. The tailored source locations beat all three matching decoys, but no treatment beats the original exact incumbent. The legalized simultaneous switch does give shortened explicit chord maxima **9.691268345 / 9.571701239**, both below target, while its actual box is still **9.751811079**. This shows reducing chord load alone did not recover the compact envelope. No ten-fold flat chord was diagnosed in any legalized endpoint, unlike the distinct n83 handoff route. This is a scoped negative, not an impossibility proof.

**Stop.** All **nine** exact CSVs pass independent Decimal, Python repr, pandas round-trip, and pandas default routes. A clean replay reproduced every saved CSV and all JSONs byte-for-byte, 3.60 s main wall time (two workers). No further fitting, offer or submission.

## Replay

From the G9 project root:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
M=autoresearch.temp8.dotty_1.n84_roles
D=n84_roles_replay
python -Wignore -m "$M.roles" submission_13.csv "$D"
python -Wignore -m autoresearch.temp8.dotty_1.target318.witness_audit "$D"
python -Wignore -m autoresearch.temp8.dotty_1.n84_handoff.chord_audit "$D"
```

Receipts: main `efb4ce12cb47a0e00d751267f307210957bb75f2f58ce5f72537a25e8157c358`; independent four-route `8377f0fdcf87cad470bdb5f6390fe08150c4a34f0957f479e7ddcd8ef8684258`; independent chord `0d5558cc8fd3f22b97d742d222ce568943407cda60c802c44b8e40a6ce45e616`. Native binary generated solely for true-unit, zero-shear SAT is not archived.

Parent independently reproduced all three receipts and every exact CSV byte-for-byte. Unpack `n84-final-evidence.tar.gz` into `autoresearch/temp8` for archived controls and receipts.
