# Small rectangles around a central packing

**No score gain.** Tile a container with four separate rectangular
motifs along the boundary, leaving an interior region for a square
packing. A motif of size a by b, a≥b, yields a container of side a+b
and a center of side a−b. Rotations and corner crops of S13 groups
provided the candidate rectangles. In the alternate form the two
horizontal and two vertical rectangles can have different sizes;
an axis-aligned grid fills the rectangular center.

- Congruent rectangles: 177,900 sampled motifs, zero geometric
  improvements over the S13 portfolio.
- Alternating rectangles: 1,032 representative motifs, 473,165
  compatible pairs tested, zero geometric improvements.
- Control: four 2×1 rectangles around one center tile produce nine
  squares at side 3 plus clearance, passing all three parsers.

The alternating screen keeps one representative per rounded width/height
bin, so this is not a packing optimality proof. Results indicate the
separating rectangles leave too much unusable space for these donor
families. Next search should allow surfaces to interlock at a motif
interface instead of enumerating denser rectangular crops.

```sh
dir=autoresearch/temp8/3body_1
export PYTHONPATH=.:"$dir/seam":"$dir/analytic" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$dir/motifs/test_pinwheel.py"
python "$dir/motifs/pinwheel.py" submissions/submission_13.csv /tmp/pinwheel
python "$dir/motifs/alternating.py" submissions/submission_13.csv /tmp/alternating.json
```
