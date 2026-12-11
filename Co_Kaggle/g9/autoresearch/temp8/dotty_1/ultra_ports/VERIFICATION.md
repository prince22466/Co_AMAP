# Open versus locked windmill seams

**No score offer.** This tests a changed construction, not a resweep of the closed-fan partition. A protected tilted square lattice can lose corners or shift rows, then entrants are generated from its real configuration-space free contours. The locked arm disallows nominal seam crossings; the otherwise identical open arm permits them. Count via finite independent-set search, then verify the actual unit-square geometry with pinned v20.

- Analytic pinwheel positive control: five open versus one locked. Actual crossing was checked by clipping entrant polygons against nominal core seams.
- Opening helps finite-bank counts at real scales, but the best large witness is 149 at 12.946072394264 (S13 n149 12.707106781187). The 147-square intact 45° example already has a protected-core span of 12.727925455, wider than S13 for 147. In that case the four centreline portals are closed, yet 13 entrants cross the nominal seam off the centreline. This distinction matters: the centreline screen is not a packing upper bound.
- A separately verified strict-conflict clique partition caps the best-count two-notch 42° pool at 156 including its 79 protected squares, even though its MILP timed out. The intact 45° pool caps at 160, still open by this test. These are finite-candidate certificates.
- Asymmetric shifts opened selected analytic portals but largest result 142 still loses. All three n17 designs were also tested directly at side 4.675529093605, tighter than its S13 side. Finite MILP maxima were 13/14/13; not general arbitrary-placement bounds.
- 18 main locked/open cases replayed their raw and polished exact parser routes. The separate unreachable-area screen removed less than one unit of area per case, not enough to rule out the real count targets. The five stored CSVs were also independently rechecked after pandas default/round-trip serialization.

From `Co_Kaggle/g9`:
```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p ports_run
python -m autoresearch.temp8.dotty_1.ultra_ports.ports ports_run/receipt.json --baseline submissions/submission_13.csv
python -m autoresearch.temp8.dotty_1.ultra_ports.guard ports_run/receipt.json ports_run/audit.json
python -m autoresearch.temp8.dotty_1.ultra_ports.cover ports_run/receipt.json ports_run/cover.json
python -m autoresearch.temp8.dotty_1.ultra_ports.shift ports_run/shift_receipt.json --baseline submissions/submission_13.csv
python -m autoresearch.temp8.dotty_1.ultra_ports.benchmark ports_run/benchmark_receipt.json --baseline submissions/submission_13.csv
```

The large finite MILPs have wall-clock limits, so replayed incumbent selection can vary. Stored witnesses and counts are from the audited run. Compact summaries omit end-point coordinate dumps; generated full receipts are available on replay. No CSV is a competition submission.
