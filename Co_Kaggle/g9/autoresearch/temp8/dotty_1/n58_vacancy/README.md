# n58 last checkpoint: simultaneous whole-square vacancy migration (n56 gate)

Start only from the two owned, four-route legal n55-derived n56 layouts at side just above 8. This does not grow, split, or shrink an entrant. Identify all actual eight-fold flat-central-chord intersections and remove at least two labels from each blocking set; grow separated vacancy shoulders to a prespecified total 8/10/12. The matched control reflects a same-size defect, then uses the exact same endpoint pipeline. A separate minimal 3/5-deletion check tests whether breaking only the essential chord labels leaves more compact material.

A linear separations pass re-centers the retained true unit squares below 8 while preserving their existing signed separating faces. For each such actual host, scan 22 evenly spaced folded bearings plus all erased bearings. For each bearing create the explicit in-box Minkowski obstacle arrangements and sample their intersections, exposed interiors and repeated full-width center grid. Reentry placements have no retained label and can land anywhere in the box. Solve all sampled full-unit relocations against one another jointly. Arrangement sampling is not a continuous multiple-placement bound.

Target side is 7.99995. Any exact 56 would count as real local improvement. An exploratory free fit would require at least 55 exact compatible units, a full-size 56th with ≤.06 peak squared-SAT penetration tolerance as specified in the run (peak itself ≤.06, summed square ≤.02), and neither central chord depth above 7. No trial reached these gates; no fit or n57/n58 attempt.

## Results

- Eight/ten/twelve deletion: all six targeted retained hosts fit, versus one of six reflected controls. The best actual whole-square reentry was **four moved + 48 retained = 52 at 7.9999468**. All four were more than .25 units from every erased site; maximum nearest-old translation was .58814, with one nearest-old bearing change >10°. Thus the vacancy did move, but it did not carry enough unit count. In the lone feasible reflected control the exact total was 48.
- Three/five deletion: best is **53** at 7.9999468, either 51 retained + 2 reentered or 53 retained and none newly seated; none of four reflected controls produced an in-box retained host. The five-drop extras barely move relative to previous slots. Everywhere the final legal count is below owned n55=7.9457710075. No score gain or upload.
- Coarse frozen-host continuum checks at novel reentry angles/centers are **inconclusive**: totals ≤64 for the best large-release host and ≤57 for each of the two minimal hosts. They are bounds, not witnesses.

The optional center-cover diagnostic is stronger than the finite candidate pool. Cover every true center by lattice cells. At a sampled bearing and cell midpoint, shrink only a *proof proxy*, not a physical entrant, so the proxy is included in any unit at any corresponding true angle/location. All feasible true centers must survive this conservative disk and proxy/SAT filtering. Partition surviving cells into cliques whose union diameters are <1: at most one unit-square center can occupy each clique, regardless of entrant angle. These bounds apply only with the re-centered retained hosts held fixed. No global exclusion.

## Replay

From the G9 project root:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -Wignore -m autoresearch.temp8.dotty_1.n58_vacancy.vacancy autoresearch/temp8/dotty_1/ultra_56 vacancy_replay
python -Wignore -m autoresearch.temp8.dotty_1.n58_vacancy.vacancy autoresearch/temp8/dotty_1/ultra_56 vacancy_minimal_replay --removals 3 5
# For each output directory, recheck all saved CSV bytes through four parsers:
python -Wignore -m autoresearch.temp8.dotty_1.target318.witness_audit vacancy_replay
```

Measured 13.178s wall for the main screen and 2.308s for its minimal check. Stable hashes: `run/receipt.json` `6a772977a60d008e010cfebd1d0b699832032ac84a1892ee79f8c6073652e6ce`, `minimal_release/receipt.json` `a0ec3c53053f5a18ffce70dc20d27c504f1176b8c206112832fe7fd5706b3fad`, `outer_run/receipt.json` `c1866badde09b14233e948952e1d7d34f86a1b3648fccd5bb4d6847d5a23c698`.

The bulky center-cell cover receipts are preserved as `receipt.json.gz`. Decompress with `gzip -dk` or regenerate them with the adjacent Python programs. Parent replay reproduced all 10 CSVs and both primary receipts byte-for-byte.
