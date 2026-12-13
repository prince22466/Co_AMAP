# Generating new donors from lattices rather than incumbent coordinates

Two constructive baselines at side 15.9997 and 17.9847:

| Method | Sub-16 | Sub-18 |
| --- | ---: | ---: |
| Two counter-rotated rigid lattices, strict compatibility | 225 | 289 |
| Two rigid lattices, 0.075 allowed overlap | 244, invalid | 296, invalid |
| One rotated lattice with independently sliding rows, three-parser verified | 238 | 302 |
| Existing S13 offers within these boxes | 241 | 307 |

The counter-rotated sweep tested 13 angles, 256 phase pairs per angle
and side, and three overlap budgets: 19,968 total matching evaluations.
The only full-count soft lead was the 244-tile layout. Trimming to 242
and refitting against two targets did not yield any valid layout under 16.

In the sliding-row construction, perpendicular row separation is at least
one unit. For each row, intersect its center line with the four wall
constraints, then place the maximum number of unit squares in that
interval. The same row angle applies to all squares. Scanned 481 angles
and 16 transverse phases per box. The two constructed best counts
verified on all three parser routes at sides 15.9988361722 and
17.9829834580. They are distinct **donors**, not submissions: their
counts at those sides are worse than existing S13.

Next: combine independently phased rotated rows with wall patches whose
angles differ from the rows. Unlike the failed rigid lattice pairing,
sliding rows begin much closer to the incumbent count. Try a mixed-patch
configuration before scaling either baseline, and keep the three-parser
gate.

```sh
dir=autoresearch/temp8/3body_1
export PYTHONPATH=.:"$dir/seam":"$dir/interlace" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$dir/lattice/test_lattices.py"
python "$dir/lattice/counter.py" /tmp/counter-lattice
python "$dir/lattice/sliding.py" /tmp/sliding-lattice.json
python "$dir/interlace/polish_mobile.py" /tmp/counter-lattice /tmp/counter-repair
```
