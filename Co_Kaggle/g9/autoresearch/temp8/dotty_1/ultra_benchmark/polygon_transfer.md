# One sealed n67 polygon-area pilot

**Retire after transfer.** The area objective improved 12/16 matched final sides versus squared SAT, and was faster in this implementation, but **neither recovered a sub-grid packing**. No score offer. Sealed S13 side scalar **8.70710678119**, grid **9.0**, preregistered 90% gate **8.736396103071**. No S13 or n66 layouts were read. The separate positive planted benchmark is in `polygon_flux.md`.

## Matched pilot

Sixteen starts share exact initial geometry by arm: four vacancy grids, four farthest-site placements, and eight independently generated mixed-room geometries. Both losses use the same centered box progression, wall penalty, evaluation caps (650 / 800 / 1050 / 1300), continuous fitter and terminal exact repair. Solver timing is kept outside the deterministic geometry receipt. All 32 final layouts passed direct decimal, pandas round-trip, and pandas default-resave routes of pinned Kaggle v20.

| Metric | Polygon area | Squared SAT |
|---|---:|---:|
| Best exact side | **9.001867430871954** | 9.067091107151490 |
| Median exact side | **9.0199072556** | 9.2017700772 |
| Sub-grid / gate passes | 0 / 0 | 0 / 0 |
| Objective evaluations, total | 59,847 | 60,800 |
| Median evaluation count | 3,800 | 3,800 |
| Median optimization CPU time | 0.337 s | 1.068 s |
| Median optimization elapsed time | 0.337 s | 1.069 s |

The ~3.17× median CPU speed ratio compares the compiled polygon implementation to the existing Python/NumPy SAT implementation on this VM, not inherent algorithmic complexity. Terminal repair was separate (median elapsed 27.5 ms area / 24.9 ms SAT). The observed improvement relative to SAT does not advance the exact score; no follow-up sweep or transfer.

## Reproduce

From repository `Co_Kaggle/g9`:
```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -Wignore -m autoresearch.temp8.dotty_1.ultra_benchmark.polygon_transfer polygon_transfer
```

Source `polygon_transfer.py` imports the calibration loss and optimizer. Deterministic `polygon_transfer/receipt.json` SHA-256 `c732f886d9e8f6fbc0ec93f2125ffc5d31e429d446ee88f515ca9155a68a0ba1`; measured time log `polygon_transfer/timings.json` SHA-256 `c0299be68fc7ab2e7cf845d88d4af4f568a30b3d7901570170d089099c35775f` (not expected to replay byte-for-byte). Both saved diagnostic CSVs were independently verified through all three parsers: area SHA-256 `5483201e9b4376cc22597201656facfdc90781750a5fefe0a71387c952930e6a`, SAT `a9a7a60128c162b61780b8d0f81070be94452b4f9e277e6d5a80f57e1667977e`. Neither is an offer. No external coordinates or Kaggle action.

Independent replay by Dotty_1 reproduced the full deterministic geometry receipt byte-for-byte, and both saved CSVs were separately accepted. Stored compact output omits optimizer traces; replay regenerates them.
