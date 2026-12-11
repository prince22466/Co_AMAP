# Shared-strip follow-up at n=309

No full legal layout below 18. Compared shared-strip displacements with and
without a penalty that redirects a horizontal contact on each of the four
wall-spanning chains into a vertical separation. Each trial first relaxed
into side 18.002, then removed the extra contact constraints and attempted
side 17.99975. Both uniform-direction and alternating-direction strips used
12 matched pairs.

| Strip mode | Refit trials | Lost all diagnosed 18-tile chains | Best follow-up LP side |
| --- | ---: | ---: | ---: |
| Uniform, control | 12 | 0 | 18.000017228 |
| Uniform, forced | 12 | 1 | 18.000071160 |
| Alternating, control | 12 | 0 | 18.000010882 |
| Alternating, forced | 12 | 3 | 18.000092705 |

At most two of the four selected edges switched vertical orientation
after release. The near-axis chain diagnostic is not a packing certificate,
and eliminating its 18-tile chains did not produce an improvement. The
matched controls are still closer to 18; skip more runs of these forced-face
variants. Try a construction with a free internal strip from the start
(eject the obstructing sites rather than move every original tile in
place), and measure tile count before polishing. No Kaggle action.

Reproduce from the 309 pilot output in `309.md`:

```sh
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
dir=autoresearch/temp8/3body_1/seam
python "$dir/test_seam.py"
python "$dir/strip309.py" /tmp/rung309 /tmp/strip309_receipt.json
python "$dir/strip309.py" /tmp/rung309 /tmp/zipped309_receipt.json --alternating
```

Unit control: two initially almost horizontally separated squares switch
to nearly vertical separation with sampled overlap below 1e-5. The final
offer gate still requires all three v20 parser routes to accept a shorter
layout with no overlap.
