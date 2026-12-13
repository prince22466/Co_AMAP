# Two-join pilot: 738 and 794

**No score improvement.** The previous 737- and 793-square layouts still fit
inside the reported target boxes. This pilot asks whether they can make room
for one more by replacing a diagonal window with a jointly selected patch.
The exterior remains fixed at both joins during the discrete search; the
subsequent refit releases centers and angles across the whole packing.

| n | Finite site pools | Zero-slack fits | Best soft start overlap | Repair attempts | Offers |
| --- | ---: | ---: | ---: | ---: | ---: |
| 738 | 192 | 0 | 0.077201 | 16 | 0 |
| 794 | 96 | 0 | 0.094878 | 16 | 0 |

All 40 zero-slack pools were ruled out, a result only about the sampled
positions, not about the geometric problem. At 738, the best repair among the
final eight distinct starts left about 0.02274 maximum overlap in the reported
box (0.02132 in a box 0.00025 below S13). At 794 the corresponding values
were 0.01957 and 0.01699. The follow-up hard LP did not fit any into a shorter
box. Earlier repo experiments at 738 already reported better soft residuals,
so this is not a new promising signal. The discrete sites had different
sources and phases but did not change the outside topology. Do not spend more
restarts on this specific fixed-exterior method.

## Reproduce

Run from `Co_Kaggle/g9` with NumPy, SciPy, pandas, mpmath and python-sat.
The four 738 anchors/patch pools and 794 one-short anchor are already
archived in Temp 5. This PR does not redistribute their coordinates:

- `autoresearch/temp5/dec10_family_border/border_{0,1,3}/partial_738.csv`
- `autoresearch/temp5/corners_633_donor/partial_738.csv`
- `autoresearch/temp5/weld_search/repair_partial_794/partial_794.csv`
- `/tmp/s13_794.csv`: copy the header and the 794 lines whose second
  field equals 794 from `submissions/submission_13.csv` with a CSV reader.

```sh
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
dir=autoresearch/temp8/3body_1/seam
t5=autoresearch/temp5
python "$dir/test_seam.py"
python "$dir/pilot.py" 738 27.656970073001 /tmp/seams738 \
  "$t5/dec10_family_border/border_0/partial_738.csv" \
  "$t5/dec10_family_border/border_1/partial_738.csv" \
  "$t5/dec10_family_border/border_3/partial_738.csv" \
  "$t5/corners_633_donor/partial_738.csv" \
  --workers 4 --seconds 1 --pockets 3 --slack 0 .025 .06 .08 .10 .12 .18 .24
python "$dir/pilot.py" 794 28.666983266915953 /tmp/seams794 \
  "$t5/weld_search/repair_partial_794/partial_794.csv" /tmp/s13_794.csv \
  --workers 2 --seconds 1 --pockets 2 --slack 0 .025 .06 .08 .10 .12
python "$dir/relax.py" /tmp/seams738 /tmp/repair738 27.656970073001 27.673041202482472
python "$dir/relax.py" /tmp/seams794 /tmp/repair794 28.666983266915953 28.68110714118064
```

A positive slack mode allows provisional overlap and wall violations. Such
starts are never offers without refitting and passing all three v20 checks.
Model limits are recorded separately from finite infeasibility. The controls
compare the SAT decisions to brute force on 36 small site pools, and check a
refitted four-square grid through all three parsers. `receipt.json` contains
the two inventories and best repair residuals.
