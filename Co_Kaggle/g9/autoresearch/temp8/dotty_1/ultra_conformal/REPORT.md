# Möbius transport of full rigid square poses

**Calibration only. No S13 improvement and no production count.**
A nonlinear complex map sends each center to its mapped position and
adds the argument of the local derivative to that tile's bearing.
The result is tested and, where required, repaired as ordinary unit
squares. A mapped center and bearing do not by themselves guarantee
wall clearance or non-overlap.

The planted inputs come from inverse-deforming independently
constructed analytical packings. Fitting only three empty landmarks
recovers the held-out mixed-bearing n5 and n10 layouts at exact sides
2.707107123 and 3.707107323. An affine transform fit to the same three
landmarks overlaps in both cases; keeping the bearings fixed also
misses the mechanism gates. These planted comparisons demonstrate the
mechanism, not performance on unfamiliar packings.

| Cold gate | Full pose | Frozen bearings | Affine displacement | Antianalytic displacement | Identity |
|---|---:|---:|---:|---:|---:|
| n5 <2.79 | 6/32 | 4/32 | 4/32 | 5/32 | 1/8 |
| n10 <3.76 | 1/28 | 0/28 | 0/28 | 0/28 | 0/7 |

The displacement controls match the full transport's RMS center
displacement. The four map settings per seed are correlated; the n5
conformal and antianalytic gates each pass on only two of eight starts.
The n10 seed 2791 failed to generate a legal input and was excluded
from every arm, without replacement. The one n10 success used the
same post-map rigid repair as the controls. Its side
**3.759139580920351** is wider than S13's **3.7071067811865476**.
All 283 generated legal CSVs, including baselines and intermediate
legal witnesses, passed original decimal, Python float, pandas
default-resave and pandas round-trip-resave routes. Only representative
CSVs are retained here.

From `Co_Kaggle/g9`:
```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
D=autoresearch.temp8.dotty_1.ultra_conformal
python -m "$D.conformal" conformal_replay
python -m "$D.conformal" conformal_replay --audit-only
gzip -dc autoresearch/temp8/dotty_1/ultra_conformal/verified/receipt.json.gz | cmp conformal_replay/receipt.json -
```

Receipt SHA-256:
`25acd4beb4da712fc00d8ce8215ed65780b3a7b56dda104acf4a2a5b9491a75a`.
No external coordinates, Kaggle upload, or proof of general
infeasibility.
