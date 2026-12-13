# Cropping oversized subdivided donors

**No score improvement.** Use integer subdivisions of S13 shapes to
make temporary packings of **1,001–1,900** unit squares. These
oversized donors are outside the ordinary n≤1,000 candidate inventory
and were not part of the earlier adjacent crop pass. Try eight
orientations and place a target-size square window optimally at the
sampled orientation using the existing rectangle sweep.

Seventy-five donors × eight orientations × twelve targets with the
largest archived gaps gave **7,200** window fits. The maximum tile
count at every target is exactly the plain grid count for its
attempted side. In particular 729/730 and 961/962 are just 27×27
and 31×31 grids, not evidence of promising near-full geometries.
None beat the S13 side. The square-window positive control passed
three-parser verification on the recovered complete groups.

The audit is finite in choice of donors and orientation. Retire this
oversized rigid-crop variant. Search needs a seam or local count gain,
not merely a larger block to crop.

```sh
dir=autoresearch/temp8/3body_1
export PYTHONPATH=.:"$dir/seam":"$dir/analytic" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
g++ -O3 -std=c++17 -Wno-return-type -I"$dir" "$dir/slabs/window.cpp" -o /tmp/slab-window
CROP_BIN=/tmp/slab-window python "$dir/slabs/test_screen.py"
python "$dir/slabs/screen.py" submissions/submission_13.csv \
  autoresearch/common/records/2026-12-09/submission_9_frontier_gaps.csv \
  /tmp/slab-window /tmp/slab-run
```
