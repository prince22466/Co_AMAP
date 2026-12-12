# Historical n962 frame recovered; finite S13 four-corner collar failed

## Historical calibration only (passed)

The [owned S3/S4 forensic result](../historical_gain/README.md) supplies a true **.06** side gap at historical n962. The builder read **no S4 poses, no target width, and no known winning donor ID**: all 388 frozen S3 scalar sides nominated the six best predicted roots for count 962, before opening those six original S3-owned pose files (PR #284, blob pinned in `frozen_manifest.json`). Their exact full-unit builds were ranked by saved side. The geometric run selected n901 and appended one ordinary guarded L-frame of **61** true upright squares, giving exact **31.560003120000**. The previously undisclosed scoring gate in the post-run scorer was **≤31.566003060000**. The untouched same-count/no-build S3 control gives **31.620003060000**. Thus 99.9999% of the known width gap was recovered. Four independent saved-byte parser paths agree for all six distinct historical output CSVs. The generator saw only the S3 donor set and count; the present retrospective report identifies the donor and should not be given to a future blind selector.

This proves historical selection/construction plumbing, **not** a new n962 topology. The present S13 n962 is already shorter than this historical result. No score gain, n962 reservation or upload; ordinary frames on S13 remain exhausted.

## Static S13 collar gate (failed)

Prespecified owned S13 donors: **n104** (small several-band geometry) and **n182** (larger mixed core). Two registrations each (.50/.50 and .35/.65). A single conservative width per donor: exact donor width +1.00005. Root and rim labels are compared as true unit squares. No allowed translations or rotations after candidate creation. The bank includes candidate seats at sampled fractional phase rows and exact intersections of Minkowski obstacle edges along four scan directions, using 8 base bearings and up to 4 donor-native variants; each candidate crosses the nominal donor outline and pays up to four explicitly displaced donor labels. Inner source tiles remain fixed. The same candidate bank is used for joint collar and quadrant-restricted independent-corner controls. A third control builds the best one-ring ordinary L-frame. The joint model requires a real crossing candidate on each side and at each corner; the postcheck requires geometric near-contact paths across all four sides **using one shared anchor for the adjacent legs at each corner**, not merely four unrelated local additions. None did.

| S13 donor and registration | Ordinary control at same test width | Independent exact count | Joint exact count | Joint physical-only finite upper |
|---|---:|---:|---:|---:|
| n104, .50/.50 | 125 | 108 | 108 | 113 |
| n104, .35/.65 | 125 | 107 | 107 | 112 |
| n182, .50/.50 | 209 | 185 | 185 | 189 |
| n182, .35/.65 | 209 | 184 | 184 | 187 |

The finite upper partitions the retained optional old/new bank into explicitly checked pairwise conflict cliques, uses only overlaps deeper than 1e-8, adds the frozen interior, and even relaxes closure for this count. This explains failure without trusting the previous fragile presolve path; the finite integer optimizer also returned an optimum for all eight solved comparisons with presolve disabled. Neither proof says anything about poses outside this finite screened bank or other registrations. Target +2 over both controls is n127/n211 respectively. Actual closure 0/4, qualifying net gain 0/4. All **10** saved S13-derived layouts (two ordinary and eight joint/independent) passed the independent four-parser audit. **Zero** beat current S13 at their own actual count, including intentional grid fallback sizes. Stop this collar branch, no physical fitter or new reservation.

## Replay

From the G9 project root, with the original project checkout containing PR #284 at the pinned Git object:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
M=autoresearch.temp8.dotty_1.four_corner_collar
A=autoresearch/temp8/dotty_1/four_corner_collar
S=autoresearch/temp8/dotty_1/run_1813/baseline/submission_details.csv
D=collar_replay
python -Wignore -m "$M.calibrate" autoresearch/temp8/dotty_1/historical_gain/baseline_sides.csv "$A/frozen_manifest.json" "$D/history" --git /path/to/Co_AMAP
python -Wignore -m "$M.collar" submission_13.csv "$S" "$D/collar"
for p in history collar; do
  python -Wignore -m autoresearch.temp8.dotty_1.target318.witness_audit "$D/$p"
done
python -Wignore -m "$M.outcome" "$D" "$S"
```

With a connector instead of an original Git checkout, materialize only the six raw line ranges in `frozen_manifest.json` into a temporary directory, with canonical CSV header standardized; invoke the historical builder with `--slices TEMP`. Scoring on that frozen library took 3.37 s. The collar comparison took ~7.5 s, two workers; the extra physical-clique and shared-anchor diagnostics do not change candidate coordinates or optimizer constraints.

Historical receipt SHA-256 `407c9c1d24715070963f5adf89b4d843680c6a6ed48442c162861d8f833262fa`, its saved-byte audit `e2e39ddd3da4336168120720813c05736dedbc18a0e42c7b4acd5adf91a8f2e6`; collar receipt `1e3548a84dcb890175a2ef1f3fe1200a0957a21157b476f80cec92d836a8475c`, its independent audit `2dad593f53ae9c5463bf956f59205cf235d02ca31c094f1cd6720563fecb46c7`. All branch effects are local and unsubmitted.

Parent replay rebuilt all ten collar layouts byte-for-byte, checked the six archived frozen-donor builder outputs from their saved bytes, and reproduced the combined outcome; it did not reread the historical Git blob. For archived controls and receipts unpack `collar-evidence.tar.gz` into `autoresearch/temp8`. The required historical and S13 scalar side tables are provided in the earlier diagnostics archives.
