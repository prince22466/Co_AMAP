# Heterogeneous rectangular modules and asymmetric five-box comparison

**No score gain or physical-fit proposal.** Only admitted S13 starting material was used. Of 25 predeclared groups, n76 is absent from the source; it was not replaced. The test excluded the parked and other-agent destination scopes listed in the specification, including n175 and n274.

The module stage uses true square extrema to maximize retained full tiles under each of 1,176 predeclared rectangular ceilings, then trims the box to the real contact support and removes genuinely grid-dominated crops. The finite library has 64 measured useful modules, of which 37 have side lengths differing by at least 0.05. The grid control is an integer grid; the single-module control gets the same budget for grid supplements. There are 282,191 feasible two-donor slicing placements across 39 of 48 ceilings, including 211,296 placements with a strictly nonsquare physical donor module. At least two distinct actual donor identities are always needed in the primary arm. There was no across-box interpenetration, stretch, angle fit, or pose solver.

| Same allowed box | Pure grid count | One real module + grid | Two different real modules | Require a nonsquare real module |
| --- | ---: | ---: | ---: | ---: |
| 22.980 | 484 | 505 | 496 | 494 |
| 29.980 | 841 | 871 | 861 | 858 |

The mixed arm beats the grid in 28 cases, but loses to the one-module control in every eligible case. Highest mixed exact result: **n861 at 29.928315144788602**, 0.1321842684 longer than S13 for n861. Strongest nonsquare exact result: **n858 at 29.94929244746455**, 0.1790658005 longer than S13 for n858. The latter uses a 6.9943649 × 8.9492908 rectangle containing 52 actual n109 units, with the distinct n505 donor and two upright rectangular supplements. The certificate stores every module's origin, retained IDs, rotation, and guarded dimensions. Mixed n496 verifies exactly at 22.970920018545947, still longer than S13 n496 by 0.2064049355.

For the asymmetric control, five different grid rectangles assemble 64 full squares at **8.000002460** without a straight slicing cut, whereas the exact guillotine subset DP requires **9.000002640** after serialization for that same multiset. The real tuple preflight considered 512 leading slicing-ranked candidates; 18 different area-plausible multisets were advanced to generic order-pair compaction. No symmetric windmill template or prescribed central module is used. Each multiset compares all 120×120 relative orders ×32 orientation assignments against the exact slicing subset DP. No compacted nonslicing result beats the best slicing DP; even the most favorable unrestricted order-pair endpoint is 0.189111 above the relevant S13 side. Only one of those 18 selected multisets includes a truly nonsquare owned donor, so the outcome is specific to this candidate generation and these tight compactions, not a general statement about non-slicing packings or other continuous layouts.

The pinned evaluator independently accepted all 10 stored CSVs through all four parser routes. The separate integer support-box audit checks every selected relative-order realization and its slicing comparison. Verified deduplicated local gain is zero; even forward integer-frame projections from the saved real witnesses offer no positive distinct destinations. No fitting or reservation is justified by this diagnostic.

Replay from `Co_Kaggle/g9`:
```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m autoresearch.common.score_official submission_13.csv --output-dir /tmp/g9-pinned-baseline --workers 2
D=/tmp/hetero-rectangle-replay
python -m autoresearch.temp8.dotty_1.hetero_rectangles.pack submission_13.csv /tmp/g9-pinned-baseline/submission_details.csv "$D"
python -m autoresearch.temp8.dotty_1.target318.witness_audit "$D"
python -m autoresearch.temp8.dotty_1.hetero_rectangles.summary "$D" /tmp/hetero-rectangle-compact.json
diff -qr --exclude=receipt.json autoresearch/temp8/dotty_1/hetero_rectangles/final "$D"
```

## Archived evidence

From `Co_Kaggle/g9`, with the pinned Submission 13 bytes at `submission_13.csv`, extract `tar -xJf autoresearch/temp8/dotty_1/check_0813/heterogeneous-rectangles-evidence.tar.xz -C autoresearch/temp8`. Archive SHA-256 `aa50d401a2203388fc384aa1672104026b83b545ee3c0a99ceb3549e501d320d`. The 1-MB primary finite-bank receipt is regenerated rather than stored; its digest is pinned in the compact `outcome.json`.
