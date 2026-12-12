# n234: prescreen all remaining second repairs

In the fixed-bearing chart after #35–148 has changed face and lost the
old support by 0.010, the retrospective bypass proof rejected 73 of 76
individual omissions. This prospective check solves exactly three wider
relaxations, with each omitted support not replaced. Every remaining
branch is already too wide, so no additional hard layout was fitted.

| Omitted contact | Certified minimum side |
|---|---:|
| #30–138 | 15.843866178 |
| #204–218 | 15.845974546 |
| #61–103 | 15.847984937 |

Bounds use integer force sums with outward row error; both ±0.65 and
±0.85 center windows yield these same rounded-down floors. Together
the two steps close the specified 76-choice, fixed-first-move menu,
not arbitrary recuts, changed bearings, or multiple new omissions.
Submission 13 n234 is 15.804554977481999; no score gain.

Run from Co_Kaggle/g9:

    D=autoresearch/temp8/dotty_1/astra63_relock234_gate
    python -B -Wignore -m autoresearch.temp8.dotty_1.astra63_relock234_gate.run --verify
    d=$(mktemp -d)
    python -B -Wignore -m autoresearch.temp8.dotty_1.astra63_relock234_gate.run "$d"
    cmp "$D/freeze.json" "$d/freeze.json"
    cmp "$D/receipt.json" "$d/receipt.json"

The first command verifies the saved integer certificates with no LP
solve. The next command regenerates them under the pinned numeric stack.
