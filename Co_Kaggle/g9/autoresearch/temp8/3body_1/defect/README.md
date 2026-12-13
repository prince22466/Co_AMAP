# Diagonal bridge construction at n=163

**No score improvement.** New geometry, generated without any donor
coordinates: two independent lattices occupy opposing diagonal
half-planes. Each shoulder tile must fit wholly inside its assigned
half-plane. A separate sliding-row bridge can cross their seam.
Maximum bipartite matching chooses the largest compatible union of
the two shoulders and the bridge. Shoulder geometry is screened in
two versions: by clipping a fixed lattice phase or by choosing a
separate optimal phase for every row after half-plane clipping.

| Shoulder model | Trial placements | Best strict count | Best at 0.065 allowed overlap |
| --- | ---: | ---: | ---: |
| Fixed phase | 5,760 | 144 | 145 |
| Independently shifted rows | 5,760 | 138 | 143 |

Both boxes, side 12.99 and side 12.9997, reach the same maxima.
No candidate reached 163 even with overlap, and the strict counts
are well below the existing S13 count of 157 in the larger box.
Small disjoint-shoulder and bridge fixtures pass the three parsers
after center hardening. Do not expand this diagonal bridge model.

Reproduce from `Co_Kaggle/g9`:

```sh
dir=autoresearch/temp8/3body_1
export PYTHONPATH=.:"$dir/seam":"$dir/lattice":"$dir/interlace" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$dir/defect/test_seam163.py"
python "$dir/defect/seam163.py" /tmp/fixed-shoulder
python "$dir/defect/seam163.py" /tmp/sliding-shoulder --sliding-shoulders
```

The receipt stores both batch sizes and the strongest geometry settings.
