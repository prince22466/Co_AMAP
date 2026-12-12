# n=94: anneal rounded-square contacts from triangular orientations

**No score offer.** Best 94-square width 10.815287963535155 (three-parser v20 acceptance), longer than the S13 grid fallback of 10.0. No result at the research target 9.98 and no Kaggle submission.

## Construction and matched test

Generate fresh triangular crystal centers at the diameter appropriate for the first disk area. Generate a single crystal, two separately oriented grains sewn across an oblique interface, or a sewn interface with an extra localized coherent warp. Initialize orientation in each grain from its analytical contact geometry and retain it weakly during the early morph. No S13 coordinates or finite axis pose bank are loaded.

Each synthetic body is the Minkowski sum of a square of side a and a disk of radius r. Its area is a²+4ar+πr². Starting near circular, anneal through increasingly planar faces, and reach a full unit square before validation. Body area increases from 0.79 to 1.0; the direct-square comparison has the same area, box, and optimizer iteration schedule and starts from the same centers and orientations. No overlap allowance is used for the final decimal checker. The rounded arm includes the explicitly stated weak early orientation anchoring; this is a method comparison, not a pure one-variable shape ablation.

For pair separation, maximize the support gap over all normals. At a square-normal endpoint this is the usual SAT projection; between adjacent face normals, the exposed core Minkowski vertex is fixed and only one additional extremum is possible, along the displacement from that vertex. Evaluate all potential exposed vertices and the endpoint normals. Disk-only distances are checked analytically. With zero rounding the implementation uses ordinary square SAT for the signs and gap where overlapping; positive distances outside the polygon are not needed for the objective.

Checks: 120 comparisons with an independent 32,768-angle numerical normal scan; max gap above sampled scan 3.557e-5, no undercut; 40 directional finite difference checks, max discrepancy 1.90e-9. A perturbed analytical five-square quincunx recovered at 2.7071086724456645 in all three v20 parser routes. The control explicitly seeds the central diagonal tile; it is a recovery benchmark, not a blind discovery. Production witness fixtures are checked as preserved coordinate strings, after a Python float64 round-trip, and after default pandas parsing and resaving.

| Metric at n=94 | Rounded-square schedule | Area-matched direct squares |
| --- | ---: | ---: |
| Median final loss at side 9.98 | 0.28488656096 | 0.48131524337 |
| Median mean folded tilt | 15.83° | 15.78° |
| Median tiles tilted >0.1° | 71 | 76 |
| Best certified repaired side | 10.8152879635 | 11.1552705966 |

Rounded scheduling reduced final loss in 7/9 matched pairs and repaired width in 8/9, but all widths were far above 10. The ample angle count alone did not rescue the crystal's contact topology. Transfer gate failed; do not extend these same crystals or rounding schedules just to sample more seeds.

## Replay

From `Co_Kaggle/g9`:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
D=autoresearch/temp8/dotty_1/ultra_94
g++ -O3 -march=native -shared -fPIC "$D/rounded.cc" -o "$D/rounded.so"
python -m autoresearch.temp8.dotty_1.ultra_94.anneal --out replay_94 --trials 9
```

Receipts: `probe/receipt.json`; `probe/best94_rounded.csv` SHA256 `d3a566332b61d43da3139f2290b1f8aaface86f7917ff49787a1ec8db55b0d3a`; `probe/recovered5.csv` SHA256 `436fa05ef3a68f05b394f77363b322fa1030b61c9c4b5ad7b73bce864d72e7e6`. The CSV files are research fixtures, not a Kaggle submission. Do not copy the generated `rounded.so` into a PR.

