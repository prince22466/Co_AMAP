# Coarse-to-fine contact-block movement

**No score change.** In the n=28 and n=106 historical tasks, form
groups of near-touching, nearly same-angle tiles from the qualified S5
starts. Move and rotate each group as one body in a halfway box, then
release the members into individual tile refinement toward the
S5-relative gate. S13 poses remain held out. Compare group caps 2,
4, 8 and 16 with direct individual-tile refinement at the same walls.

| n | Trials | Best max violation, direct | Best max violation, blocks | Shorter LP fit |
| --- | ---: | ---: | ---: | ---: |
| 28 | 21 | 0.0008410 | 0.0007834 (cap 4) | None |
| 106 | 21 | 0.0007558 | 0.0007471 (cap 2) | None |

All 42 runs failed the stronger gate. This is a geometric proxy,
not an improvement in the v20 score. Test fixtures confirm bounded
group sizes, preserved within-block distances under motion, and
an exact verified final fit on a small four-tile layout. The
group experiment differs from randomly turning a patch: all contact
groups get joint parameters in the coarse step, then are released.

Retire the coarse-to-fine variant on these S5 starting geometries.
Neither more solver time nor an extra refinement schedule remedies
the absence of a structural gain so far.

```sh
dir=autoresearch/temp8/3body_1
export PYTHONPATH=.:"$dir/seam":"$dir/analytic" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$dir/calibration/test_blocks.py"
python "$dir/calibration/blocks.py" submissions/submission_5.csv /tmp/blocks.json
```
