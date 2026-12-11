# Periodic cell to open box, small calibration only

**No score offer.** Precondition fractional centers in a rectangular or
sheared cell with wraparound polygon contacts. Select a cyclic origin,
then release wrap interactions, raise open-wall penalties and remove shear
as the side contracts. Against it, a matched direct-open pipeline gets the
same seeds, cell schedule, two shortlist slots and evaluation caps; it uses
one uncut chart and one ranked cut, while the periodic arm uses two ranked
cuts. This is a pipeline comparison, not isolation of periodic weight.

- The planted five-square mixed packing was recovered after 16/16
  synthetic origin shifts by cutting the cell, versus 1/16 at the initial
  wrapped origin. Periodic polygon gradients matched directional finite
  differences within 1.1e-9 in the saved check.
- Blind n10: periodic-to-open won 24/32 pairs; median widths 3.7703505078
  versus 4.0006210455. But the best direct result, **3.708872593252646**,
  beats the best periodic one, **3.710783871659968**. Both miss the
  predeclared 3.70825 gate, and neither improves S13. No production count.
  All 128 finalist attempts passed the metric's three CSV routes. The
  four saved examples also pass Python repr-float and pandas round-trips.
- In the independent frozen-cut audit the minimum guarded number of pierced
  tiles at the pre-cut cell had median three for periodic, two for direct.
  The selected heuristic chart (best among the ranked cuts) pierced a
  median of two more tiles than the frozen optimum in each arm. This audit
  applies to frozen positions, not packings after the stages move tiles.

Run from `Co_Kaggle/g9`:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m autoresearch.temp8.dotty_1.ultra_benchmark.periodic_open periodic_replay
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m autoresearch.temp8.dotty_1.ultra_benchmark.periodic_frozen_audit periodic_replay
gzip -dc autoresearch/temp8/dotty_1/ultra_benchmark/periodic_open/receipt.json.gz | cmp periodic_replay/receipt.json -
```

Independent clean replay matched the receipt and all four example CSVs
byte-for-byte. The orthogonal subset of the guarded cut diagnostic also
has independent projected-vertex and exact n5 tests in `dotty_1/cut_audit`.
