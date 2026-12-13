# Disk-to-square continuation at n=28

**No score improvement.** Compare from-scratch 28-square starts with
the same initial centers and rotations, same six wall settings, and
same optimization budget. The treatment starts with inscribed disks,
then interpolates the directional support function to that of a unit
square. The intermediate rounded shapes are a search device only.
We only run strict square checks at the full-square end and never
count an intermediate shape as a tile packing.

Thirty paired starts (360 relaxation stages) produced a best exact
side of 5.9804907059 for the morph and 6.0000004912 for the control
with this particular neighbor/gradient routine. Both are well behind
the 5.8284271252 classical verified fixture, let alone the stronger
5.8248429128 gate. The earlier global test used a different optimizer
and found 5.9656269216. Directly testing whether packing disks first
helped does not justify scaling it.

The gap proxy uses five candidate separating axes at intermediate
shapes, not a complete rounded-polygon oracle. Its endpoints agree
with disk distance and square SAT feasibility in the tests. A small
four-tile treatment reaches an exact valid square layout, including
the two parser transports.

```sh
dir=autoresearch/temp8/3body_1
export PYTHONPATH=.:"$dir/seam" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$dir/calibration/test_morph.py"
python "$dir/calibration/morph.py" /tmp/morph-28
```
