# Remove and rebuild a corridor at n=309

No full 309-square candidate. Unlike the contact rewiring test, this pilot
removes 10–40 sites from the S13 308-square geometry at side 17.9998 and
chooses a replacement corridor. There are five cut positions, three
skews, two widths and two reaches. A matched control uses local
perturbations only; the free pool also adds eight rotated grids and nine
phase pairs. Site selection must fit one more square than was removed.
The positions outside the corridor remain fixed during selection.

| Pool | Cuts where zero-slack search ruled out 309 | Timed out | Sites per cut |
| --- | ---: | ---: | ---: |
| Local perturbations | 60 | 0 | 96–739 |
| Local + independent grids | 60 | 0 | 310–2,639 |

Those decisions apply only to the sampled sites and fixed exteriors.
Positive control: the free corridor recovered nine squares from an
eight-square grid with one hole, and the repaired CSV passed all three
v20 parser routes at side 3.16666675; the local pool did not find nine.
This confirms the new pool can do something the control cannot, but not
on this 308-square donor. No score change.

After the independent-grid corridor and the coupled contact approaches
both failed on this donor, avoid another broader sweep of the same
geometry. For a different starting topology, test a different place in
the subgrid-deficit family such as the n=250 target in PR #289, or an
internal vacancy shared by two **moving** outer parts, not a crop of this
fixed exterior.

Replay with the S13 n=308 group from `309.md`:

```sh
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
dir=autoresearch/temp8/3body_1/seam
python "$dir/test_seam.py"
python "$dir/corridor309.py" /tmp/s13_308.csv /tmp/corridor309
```
