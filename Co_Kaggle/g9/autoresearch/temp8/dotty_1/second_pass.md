# Second pass: score leverage and row infill

No improving packing was found. All numbers are local or conditional.

## Where a single new family could cross 22.04

[Squares Project's frontier](https://squaremath.org/frontier.html) gives both
known feasible sides and independently checked lower bounds. Of 441
Submission 13 grid fallbacks, 130 can be screened out using recorded matching
bounds, perfect-square area, or the
[checked deficit-three family](https://evand.github.io/square-packing/k2m3/).
Deprioritize 42 more using the [deficit-four](https://evand.github.io/square-packing/k2m4/)
and [deficit-five](https://squaremath.org/result/t-298.html) reports; those
reports are not treated as independently confirmed across all sizes.

If a packing of n tiles fits in side L, adding t integer-width rows and
columns around it gives n+t(2 floor(L)+t) tiles in side L+t. Smaller sizes
are possible by removing tiles. Invert that projection against Submission 13
and require a gain exceeding 0.037132078. A shortlist, after excluding the
reports above:

| Seed n | Known feasible side | Verified lower bound | New side that would suffice with extensions |
|---:|---:|---:|---:|
| 318 | 18 | 17.97459519 | 17.9847 |
| 283 | 17 | 16.97247644 | 16.9838 |
| 250 | 16 | 15.96849099 | 15.9827 |

The `n=318` scenario would improve 55 sizes and reach approximately 22.03976
locally, before clearance and exact-file checks. The best known arrangement in
the [case record](https://squaremath.org/cases/318.html) is still the grid.
That makes it a high-upside research bet, not a likely or claimed win.
No externally sourced coordinates were read or imported. The
[Kaggle rules](https://www.kaggle.com/competitions/squares-in-squares/rules)
discuss eligible external data separately from the original-work and
licensing requirements.

## Measured search results

Rows of axis-aligned squares filled the empty intervals around a rotated
core. Searches allow independent x starts across the rows, but use one
vertical row phase for a given layout. The existing pinned v20 metric
checks any output on direct text and a Python float64 round trip; it is
not the full three-parser release gate.

- Broad run: 4,543,575 placements over 37 baseline cores; zero offers.
- Focused n=318 run at side 17.9847: 16,275 placements, generated at most
  307 tiles and no full candidate. The count is from geometry screening,
  not a certified packing.
- Existing seam donors n=737/738 and n=793/794, after removing near-axis
  tiles, topped out at 712/738 and 767/794 in their respective published
  target boxes. No full candidate.
- Positive control: from the n=5 group alone, generated 10 tiles in side
  3.79920004, accepted directly and after float64 round trip. This is
  worse than the n=10 packing already in Submission 13.

Use new seam geometries or separately phased regions next, not a bigger
sweep of the same single-phase pattern.

## Reproduction from Co_Kaggle/g9

```sh
export PYTHONPATH=.
D=autoresearch/temp8/dotty_1
B=submissions/submission_13.csv
O=/tmp/temp8-row
mkdir -p "$O"
g++ -std=c++17 -O3 -Wall -Wextra "$D/row_infill.cpp" -o "$O/infill"
python "$D/row_infill.py" "$B" "$O/infill" "$O/broad.csv"
python "$D/row_infill.py" "$B" "$O/infill" "$O/focus318.csv" --focus 318 \
  --side 17.9847 --min-core 150 --max-core 318
for t in .001 .05 .5; do
  python "$D/row_infill.py" "$B" "$O/infill" "$O/seam738-$t.csv" \
    --focus 738 --side 27.65696997 --max-core 1000 --donors 737 738 --tilt-degrees "$t"
  python "$D/row_infill.py" "$B" "$O/infill" "$O/seam794-$t.csv" \
    --focus 794 --side 28.66698316 --max-core 1000 --donors 793 794 --tilt-degrees "$t"
done
head -6 "$B" > "$O/control_5.csv"
python "$D/row_infill.py" "$O/control_5.csv" "$O/infill" "$O/control_10.csv" \
  --focus 10 --side 3.8
curl -fLSs https://squaremath.org/frontier.html -o "$O/frontier.html"
python "$D/frontier_budget.py" "$B" "$O/frontier.html"
```

Submission 13 SHA-256: `ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616`.
Frontier HTML as retrieved on 2026-12-11 SHA-256:
`ff686b445a8003a85b8cb3c5d65001b27cbb3fa27c8fef1a375e2c0579589f31`.
