# Where Submission 14 can gain 0.03713

**Status: no new winning packing; no Kaggle submission.** Re-ranked the fixed
December 7 reported-side snapshot against the actual Submission 13 bytes. A
reported side is a benchmark, not a coordinate offer or a proven lower bound.
Each gain is `(incumbent side − candidate side) / sqrt(n)`.

| Screen | Result |
| --- | ---: |
| S13 exact local v20 | 22.077132078057 |
| Gain needed for strict <22.04 | >0.037132078057 |
| 410 non-square and 31 perfect-square grid fallbacks | Four lower reported targets, totaling 0.000300551 |
| Submissions 1–6, Temp 6 and Temp 7 saved portfolios | Zero geometric side improvements >1e-8 |
| Largest 10 gaps to reported sides | 0.004871178 combined |
| All 356 positive gaps to reported sides | 0.049107862 combined |
| Top benchmark matches needed if no gains exceed recorded sides | 150 |
| Available benchmark gain at n=251–500 / 501–750 / 751–1000 | 0.013429 / 0.014524 / 0.020938 |

The 150 figure refers to the smallest count from this ranked set assuming an
exact match to every selected target. It is not a forecast or a lower bound
for an algorithm that beats those targets.

## New probe: rotate and crop together

On the 12 highest-gap targets, examined every S13 donor from n through n+32
that exists. For each of 241 donor/target pairs, sampled 201 rigid rotations
from −0.100 to +0.100 radians in 0.001-radian steps; the shared sweep chooses
window translation independently at every angle. Across 48,441 screens,
**zero improvements**. A four-square grid positive control recovered
all four tiles at side ~2.00000000024. The experiment is not exhaustive over
angles or layouts. The best donor count at a strictly smaller box was 445/456,
708/738, and 763/794. Do not scale this scan before getting a new geometry.

## Prioritize transfer, not more restarts

1. **Start with the k²+k−18 construction family.** Temp 5 independently found
   one-short donors for 738 (737 tiles) and 794 (793 tiles), each inside the
   corresponding frontier box. Simple borders and two-piece welds already
   stalled there. Try a three-piece diagonal seam: reserve the seam while
   choosing both major pieces, solve the two junctions jointly, and refit the
   full layout before exact verification. Use the existing complete layouts
   and one-short donors as fixed-budget controls. Other natural transfer tests
   are n=632, 852 and 912. Across all members of this count family the
   reported gaps sum to 0.002436; common counts do not prove common geometry.
2. **Make transfer a gate.** First win one case, then run the same generator on
   two other family members with no hand-tuned placement. Only scale once it
   gets smaller, full-count, three-parser v20 passes on at least two sizes.
   Then try neighboring families, including k²+k−6 (414, 456, 500, 696).
   Even the ten most promising k²+k+d count buckets total only 0.021668 in the
   snapshot. A reusable solver or substantially better constructions are
   needed; one family cannot supply the entire improvement.
3. **Run an independent public-construction lane.** Audit new public
   *methods* and independently reproduce good constructions. Temp 5
   attributes the two previous large gains to publicly described welds and
   subsequent polishing. Before importing or redistributing anyone's
   coordinates, verify the specific competition's rules, dataset license and
   attribution; this audit imported no external coordinates. Keep accepted
   deltas in one ledger and regenerate the whole CSV from the hardened
   baseline, then pass the exact and both round-trip parser checks.

## Replay

From this directory, stage Submission 13 as `s13.csv`, Submissions 1–6 as
`s1.csv` through `s6.csv`, and `temp6/submission.csv` and
`temp7/submission.csv` as `t6.csv` and `t7.csv`. Stage
`common/records/2026-12-09/submission_9_frontier_gaps.csv` as `gaps.csv`.
`scope.sha256` pins the inputs. NumPy is needed for side measurements.

```sh
sha256sum -c scope.sha256
python portfolio.py
g++ -O3 -std=c++17 rotated_crop.cpp -o rotated_crop
python rotated_crop_input.py | ./rotated_crop > rotated_crop.out
```

Columns are target n, donor m, best tile count at the incumbent minus 1e-8,
angle samples matching the reported box and the halfway box, best side,
best angle, and zero-based tile indexes if there was a hit. Review a proposed
hit with the three-parser evaluator rather than trusting the float screen.
