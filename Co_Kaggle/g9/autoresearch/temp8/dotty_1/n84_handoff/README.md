# n84: one enclosed full-unit handoff from n83, no score improvement

Owned S13 n83 is exact **9.634757648631090**; the n84 incumbent is **9.697934799014926**. No incumbent n84 poses enter the fitter. The reserved material test is **≤9.692934799014920**.

The strongest sampled frozen inlet supports a side **.63467844**. Enclosing a true unit at that mouth gives **.26667016** pair penetration, too much for the entry gate. The finite nonrigid operator moves two flanking upright blockers (22/30) and bends/inwards-translates the common tilted blocker (71). Two waves carry measured lost clearance into old contact neighbors, including their different bearings. The decoy leaves the full inlet pose and identical immediate blocker changes, but permutes subsequent vectors among nearby old labels in the same orientation family. No held separating faces, smaller entrant, external donor, or other mouth is fitted.

The preflight requires both variants to keep all 84 full squares inside the intended test width, with pair peak ≤.20, squared overlap sum ≤.130, ≥5 moved old centers (> .018), ≥2 old angles changed by >3°, and ≥5 old changed contacts. Only **one of 12** matched finite pulses passed both arms: peak **.14725445** each, energies **.05770206 / .12015370**, 9/8 moved centers and 3 changed angles in each. The strongest unpaired coupled peak .10334717 was not fitted because its matched decoy missed the gate. Soft overlaps are not legal layouts.

| Arm | Best exact n84 side | Actual polygon chord maxima |
|---|---:|---|
| Coupled handoff | 10.000003687291334 | 9.562965535 / 10.000000000 |
| Matched decoy | 10.000001570997465 | 9.522545458 / 10.000000000 |

The same seven walls and **2,105 native true-unit calls per arm** produced no shorter n84. Both saved layouts acquired an actual common ten-unit chord along the second axis. With independent rotations limited to ±.10 rad it survives each individual relevant center-component displacement smaller than **.24355 / .24141**. This is a local obstruction, not global impossibility. No second search or offer.

Both saved witnesses pass independent Decimal, Python repr, pandas round-trip, and pandas default routes. A clean replay reproduced both CSVs and all JSONs byte-for-byte, 2.20 s main wall time and at most two workers.

## Replay

From the G9 project root:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
M=autoresearch.temp8.dotty_1.n84_handoff
D=n84_handoff_replay
python -Wignore -m "$M.handoff" submission_13.csv "$D"
python -Wignore -m autoresearch.temp8.dotty_1.target318.witness_audit "$D"
python -Wignore -m "$M.chord_audit" "$D"
```

Main receipt `6fd1cf74b9d185f0e909ce3d0b5d78f24df823567cd036e3d828ab74def9d84d`; four-route `a6415effdeb448622ac9336445dc285a4698f3363d46e7835c4321120ee7f9bc`; chord `e1fde97728b10301d56e30f8766346b48e449fb76b3a883c3d639f1f8b4b5876`. Witnesses: `run/case3_{coupled,decoy}_84.csv`. The generated `shear.so` binary is not an artifact: only true unit sides and zero shear were used.

Parent replay reproduced all documented receipts and saved CSVs byte-for-byte. Unpack `../n84_handoff/n84-first-evidence.tar.gz` into `autoresearch/temp8` for archive paths.
