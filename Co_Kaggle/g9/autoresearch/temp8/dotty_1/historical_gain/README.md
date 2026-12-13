# G9 historical gains and a genuine transfer calibration

**Best documented owned mechanism: compact diagonal-lane donor, then exact upright integer L-frame extension.** [Merged PR #284](https://github.com/prince22466/Co_AMAP/pull/284) describes independently generated S3 diagonal 45° lanes with upright corner grids, and S4's selection of smaller-packing extensions. S2→S3 was a **4.304046729** point gain for the whole new construction portfolio, not hundreds of independent discoveries. S3→S4 gained **0.112054689** overall. The audit checked 21 improving S4 destinations and **every one** contains all of its hypothesized S3 donor positions under one square rotation/reflection and one translation; all additional units are upright, with the exact predicted frame cardinality. Largest normalized center error among those matches is 2.52e−15 and largest bearing-matching error is 5.11e−12 radians. They trace to **10 actual earlier donors**, contributing **0.047790001** points in those destinations, verified by side replay and source geometry, not by sharing a rounded width. For example, n102 accounts for n123/n146 together (.008646378), n26 for n37/n50 (.007645509), and the same n401 donor accounts for four sizes, n442/485/530/577. Other S4 gains are not assigned wholesale to frames; over .05495 of the S3→S4 aggregate comes from n5 alone.

This is strong attribution for the earlier owned procedure, not evidence that replaying it on **S13** will help. The already-closed ordinary S13 frame closure made no gain; do not rank a standalone regular framing attempt.

## What moved the recorded S6–S13 score

| Step | Improvement in points | What the repository establishes |
|---|---:|---|
| S6→S7 | 0.011023959356 | Historical geometric replay, agrees with displayed scores; 136 destinations gained over 1e−6 points. Largest n291/n178/n228/n628. The accessible ledger labels scores but does not link this change to a per-destination source or original solver; S7's full CSV was not available at the checked main path. |
| S7→S8 | 0.000006074323 | Geometry-replay S7 anchor to pinned v20 S8. Dominated by public refreshes n694/n926 and rational witnesses, with a much smaller documented local LP term. |
| S8→S9 | 0.000019434434 | One imported Boxed In n864, no new local geometry. |
| S9→S10 | **−0.016624999425** | Observed worse score reproduced by simulated n367 decimal→float64 resave causing a grid fallback; not a new geometric loss or proof of Kaggle's exact internal parse steps. Excluded from adjacent geometric totals. |
| S9→S11 | 0.001412834794 | Two imported public valid packings at n367/n491. One diagonal-weld/Hopper lineage, sharing the published n261 donor; n491 used n367+n261. Tiny local n491 parser-target precision polish is not authorship of the new shape. |
| S11→S12 | 0.000006666437 | Cached archive substitutions: n962 accounts for practically all, n332 is only 2.92e−12. |
| S12→S13 | 0.000150617298 | 44 Hopper-imported destinations, 0.000150592488, and a real but tiny **0.000000024810** local contraction/fixed-angle LP contribution from n637/785/908. n908 appears in both passes, hence 46 distinct changed sizes. |

The S6→S7 leap is about **87.36%** of the whole measured 0.012619587 S6→S13 improvement. Matching published score/width to a known construction is insufficient attribution for that step, and unproven provenance is not treated as either original or imported. The [ledger](https://github.com/prince22466/Co_AMAP/blob/main/Co_Kaggle/g9/submissions/submissions.txt) and version-specific archive logs are in `manifest.json`. All later review data here are **scalars and source credits**, not copied third-party placement coordinates.

## Predeclare a larger historical fixture; no fitting or new target today

**n962 in original S3→S4 only.** Re-opened both historical owned slices under the exact local pinned v20, using Decimal, Python repr and pandas round-trip/default parse-and-save. S3 legal start **31.6200030600000000**, S4 legal reference **31.5600030600000000**: true known width gain **.0600000000**, equivalent to **.001934477641** v20 points. Geometry audit matches **901/901** S3 n901 centers with zero maximum numeric center error after translation, plus exactly **61** upright frame squares in the S4 n962 witness; S3 n901 itself passes four routes at **30.5600029600000000**. That is a causally useful old owned transfer, not the later externally improved S12 n962.

Before a future calibration, supply only the pre-S4 S3 donor library, exact width acceptance scalar **≤31.56600306** (90% of true known gain), and a fixed count of 962. Seal the S4 n962 pose rows and the donor identity from the optimizer/selector. A no-build/ordinary same-count control starts at S3 n962 and receives the same fit/verification allowance, if any. Select a donor and build a true full-count square with fresh geometry, pass all four actual archived routes, and only then unseal for a lineage check. A failure is an implementation/selection failure. A pass **only calibrates the ability to discover and rebuild an existing simple frame from frozen earlier material**, not novel topology, a new n962 target, or a score gain in S13. This retrospective receipt already identifies the donor, so keep it out of the calibration process too.

A genuinely different extension worth an independent gate, not a reservation: **one closed four-corner interleaving collar**. Cut shallow notches in the old donor's real contour at all four corners, let a ring of true full-unit upright and angled contacts cross the nominal donor boundary, and require one connected exchange that links all four corners rather than independent side infill or a single rigid graft. Charge displaced donor units against the total occupancy. At the same fixed width, compare a bounded joint finite seat/conflict model with matched independent-corner placement and best ordinary frame. Before any full-count polishing, insist on an exact legal net +2 occupied seats over both controls, and audit actual surviving across-interface seats on every leg; if the matched-capacity upper bound excludes this within the bank, or the selected branch cannot certify it on all four routes, stop the branch. This is a falsifiable discrete geometry test, not a claim that the collar works. A future incumbent offer still needs strict exact score gain and separate preflight.

## Reproduce

From the G9 project root, with the archived score helpers on PYTHONPATH, and a Git checkout containing PR #284 merge commit `9cc377750b03d75379d70636bca78013aed69a77`:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
D=autoresearch/temp8/dotty_1/historical_gain
python -Wignore -m autoresearch.temp8.dotty_1.historical_gain.extract /path/to/Co_AMAP "$D"
python -Wignore -m autoresearch.temp8.dotty_1.historical_gain.numeric "$D"
```

The extractor checks both original Git blob SHAs, creates only ephemeral coordinate slices and runs the audit; no positions are saved in this artifact. `manifest.json` includes the 1-based line intervals for connector-based replay if no Git checkout is available. The ephemeral ancestry audit took 2.3 s here. `ancestry.json` records 21 geometric matches and three exact four-route historical verifications; `forensic.json` reports the score reconciliation and root-deduplicated gain. Baseline side table is the checked-in Temp 1 geometry replay; later v20 score receipts and public display rounding are clearly distinguished. No new fitting or submission occurred.

The numeric side table is in `../ultra_coincidence/coincidence-evidence.tar.gz` (unpack in `autoresearch/temp8`). Parent reproduced the score/provenance arithmetic from the saved ancestry receipt byte-for-byte. The archived Git blobs are needed to regenerate the geometric ancestry receipt separately.
