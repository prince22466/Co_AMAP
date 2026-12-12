# Four fixed-tilt whole-bank refill gates

These are fixed-material capacity certificates, not packings. We chose four real owned source counts before geometry work and gave each an enclosing width strictly below the next count's S13 scalar. For each, the source itself passes the pinned raw v20 evaluation, and one centered mount retains only its already tilted squares. The original upright squares are *all* released. No target poses were parsed.

| Source → target | Test width | Held tilts | Uprights needed | Certified at most, in either scan direction |
| --- | ---: | ---: | ---: | ---: |
| 128 → 129 | 11.8699 | 26 | 103 | 102 |
| 150 → 151 | 12.8227 | 66 | 85 | 84 |
| 174 → 175 | 13.7639 | 16 | 159 | 158 |
| 227 → 228 | 15.5959 | 54 | 174 | 173 |

`preflight.py` imports the adjacent `phasefinder.py` from the phasefinder module (e.g. include `../phasefinder` on PYTHONPATH). It scouts non-centered phase events numerically, then rechecks one selected phase per direction with 55-digit outward interval arithmetic. Coordinates of the held source tiles move only by one common decimal translation, so the exact source's relative geometry is unchanged. For each registered line the checker removes only disjoint, inward-rounded occupied cores, and validates all corners of the line-band/core rectangle using the exact tile-frame strips. Summing floors of the resulting **overstated** free intervals bounds generic upright refill. All eight phase witnesses retain the certified count under ±1e-8, leaving room for a generic shift off the hypothetical upright boundaries. No assumption of exact completeness is made for numerical phase selection.

No physical row fitter was run because each case failed that necessary gate. The four conclusions hold for arbitrary **upright** positions with exactly this mounted tilted material. If instead new nonupright tiles are allowed, or the tilted material itself moves, these checks do not exclude a better arrangement. We checked the simple single-extra nearest-chord test as a diagnostic; none of these selected phases independently rules out one extra tilted tile plus the original number of uprights.

    PYTHONPATH=../phasefinder:/path/to/Co_Kaggle/g9 python preflight.py /path/to/s13.csv >/tmp/refill-summary.jsonl
    sha256sum receipt.json

No score change or submission.
