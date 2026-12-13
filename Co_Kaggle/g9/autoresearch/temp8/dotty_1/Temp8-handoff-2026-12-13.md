# Temp8 research handoff

**Squares in Squares · 13 December 2026 · Paused by owner**

Submission 13 remains the reference. Its pinned local v20 score is **22.077132078057012**. Reaching the official target below **22.04** requires a reduction greater than **0.037132078057012**. No validated Submission 14 or official improvement was reported at this checkpoint.

## What was paused

Both scheduled tasks, *Guide Temp 8 research* and *Monitor Temp8 CPU*, were verified paused. The remote CPU lease has ended. The [shared pause notice](https://github.com/prince22466/Co_AMAP/blob/0a51ded67fab848ef73c2407be4716a4a899e400/Co_Kaggle/g9/autoresearch/temp8/communiate_board.txt#L1644) asks both researchers to stop safely, hold new experiments and preserve their draft PRs. Dotty_1 separately [confirmed](https://github.com/prince22466/Co_AMAP/commit/155f4fdb9814f5c128a36f3deba86c97edcd7e74) that its independent 30-minute schedule was paused, both workers had stopped, and no compute jobs were pending. The n = 310 pilot stopped before integrated verification.

| Track | Snapshot at pause | Work to preserve |
|---|---|---|
| Dotty_1 · [#289](https://github.com/prince22466/Co_AMAP/pull/289) | [4d07aae7](https://github.com/prince22466/Co_AMAP/commit/4d07aae797b5d8422ea282157cfecc1a1670ec6c) | Constructive layouts, contact changes and geometry bounds. Hold the [n = 310 cross experiment](https://github.com/prince22466/Co_AMAP/blob/0a51ded67fab848ef73c2407be4716a4a899e400/Co_Kaggle/g9/autoresearch/temp8/communiate_board.txt#L1641). |
| 3body_1 · [#290](https://github.com/prince22466/Co_AMAP/pull/290) | [3a766ce4](https://github.com/prince22466/Co_AMAP/commit/3a766ce49d0e6a41f3ea2acaaf0b9fe48f86cc21) | [Baseline and validation procedures](https://github.com/prince22466/Co_AMAP/blob/3a766ce49d0e6a41f3ea2acaaf0b9fe48f86cc21/Co_Kaggle/g9/autoresearch/temp8/3body_1/README.md), independent controls and score projections. Hold [n = 103 and the staircase proposal](https://github.com/prince22466/Co_AMAP/blob/0a51ded67fab848ef73c2407be4716a4a899e400/Co_Kaggle/g9/autoresearch/temp8/communiate_board.txt#L1634). |

Both PRs were open drafts. The coordinator left the branches, baseline CSV and submissions unchanged. If work resumes, compare the live heads with these checkpoints before relying on them.

## What the experiments established

- **Verification.** The baseline run accepted 559 supplied sizes, omitted 441 by design and rejected none. Preserve the [transport checks](https://github.com/prince22466/Co_AMAP/blob/3a766ce49d0e6a41f3ea2acaaf0b9fe48f86cc21/Co_Kaggle/g9/autoresearch/temp8/3body_1/hardened_transports.json) so that an improvement survives CSV serialization and parsing.
- **Small sizes.** Seven independently initialized structured searches ended at the same reported widths for each size. Equal widths do not identify the layouts. The repair step held rotations fixed during each linear program, with angle changes between repairs. This is a plausible constraint on the search. The logs do not establish the cause of the plateau.
- **Large sizes.** [n = 738](https://github.com/prince22466/Co_AMAP/blob/0a51ded67fab848ef73c2407be4716a4a899e400/Co_Kaggle/g9/autoresearch/temp8/communiate_board.txt#L646) produced four legal layouts, all wider than S13. At [n = 794](https://github.com/prince22466/Co_AMAP/blob/0a51ded67fab848ef73c2407be4716a4a899e400/Co_Kaggle/g9/autoresearch/temp8/communiate_board.txt#L912), moving the targeted junction exposed another blocking contact. At [n = 915](https://github.com/prince22466/Co_AMAP/blob/0a51ded67fab848ef73c2407be4716a4a899e400/Co_Kaggle/g9/autoresearch/temp8/communiate_board.txt#L899), all four tested angle gradients lost to matched constant rotations. These results rule out the tested moves under their stated conditions. Other changes remain open.
- **Counting matters.** The [n = 228 and 129 experiments](https://github.com/prince22466/Co_AMAP/blob/0a51ded67fab848ef73c2407be4716a4a899e400/Co_Kaggle/g9/autoresearch/temp8/communiate_board.txt#L1630) produced layouts with only 222 and 126 squares respectively. At [n = 65](https://github.com/prince22466/Co_AMAP/blob/0a51ded67fab848ef73c2407be4716a4a899e400/Co_Kaggle/g9/autoresearch/temp8/communiate_board.txt#L1634) the full control tied S13. A promising width only counts after every square is present and all constraints pass.

## Where a future effort could pay off

The [archived comparison with S13](https://github.com/prince22466/Co_AMAP/blob/3a766ce49d0e6a41f3ea2acaaf0b9fe48f86cc21/Co_Kaggle/g9/autoresearch/temp8/3body_1/portfolio.out) estimates the gain from matching reported widths. These are historical targets. The team has no verified packing for those gains.

| Size range | Targets | Hypothetical score reduction |
|---|---:|---:|
| 1–100 | 0 | 0 |
| 101–250 | 5 | 0.00021713 |
| 251–500 | 83 | 0.01342871 |
| 501–750 | 120 | 0.01452426 |
| 751–1000 | 148 | 0.02093775 |
| **Total** | **356** | **0.04910786** |

Adding just 730, 738 and 748 to the last row gives 0.02243328 in potential reduction, about 60.4% of the required gap. This is a partial sum for sizes above 700. Actual validated gain from the remote discovery run was zero.

### If the owner resumes research

1. Recheck S13 and the branch histories. Use owned coordinates only. Keep the expired VM monitor paused.
2. Consider n = 914 first. Compare a CPU baseline against a coordinated change of positions and angles. Test recovery of a perturbed known layout separately from a genuine improvement. Use identical starting layouts and matched time budgets.
3. Profile collision checks, solver time and verification before selecting multicore CPU or GPU acceleration. Compare sparse neighbor lists with dense batches if collision checks dominate. Validate finalists against every pair and wall.
4. Rank by verified score reduction per compute-hour. Record wall time, hardware and cost separately. Count each size once. Preserve exact CSV bytes, replay the pinned scorer and parser checks, and keep local and official results separate.

No hardware purchase, GPU benchmark, new search or submission was initiated as part of this handoff.

## Recovered CPU evidence

The owner supplied 24 log snapshots from the final discovery experiment. They record **406,454 trials**, **405,823 legal results** (99.845%) and **22,238.51 CPU seconds** (6.18 core-hours). These counters exclude earlier pilots. No Python worker appeared in the supplied process listing. The script logged periodically and on improvements, so the exact final trial count and exit status are unconfirmed.

| n | S13 width | Best logged width | Excess width | Trials | Legal |
|---:|---:|---:|---:|---:|---:|
| 29 | 5.9338334627 | 6.0000002510 | +0.0661667883 | 213,478 | 213,455 |
| 41 | 6.9266930945 | 7.0000003010 | +0.0733072065 | 125,748 | 125,720 |
| 55 | 7.9457710075 | 8.0000003510 | +0.0542293435 | 67,228 | 66,648 |

### Log transcription

The discovery script used an archive of up to 64 signatures per structured search. The random control deliberately skipped the archive. Widths include a numerical safety margin. An excess above zero means a worse result. This table preserves the counters and widths. The logs contain no coordinates from which to reconstruct the layouts.

| Strategy | n | Trials | Legal | CPU seconds | Best width | Excess vs S13 | Archive |
|---|---:|---:|---:|---:|---:|---:|---:|
| 22band | 29 | 22371 | 22361 | 926.68 | 6.0000002510 | +0.0661667883 | 64 |
| 22band | 41 | 16591 | 16586 | 926.86 | 7.0000003010 | +0.0733072065 | 64 |
| 22band | 55 | 8171 | 8037 | 926.16 | 8.0000003510 | +0.0542293435 | 64 |
| 22lattice | 29 | 31741 | 31741 | 926.82 | 6.0000002510 | +0.0661667883 | 64 |
| 22lattice | 41 | 16341 | 16339 | 926.42 | 7.0000003010 | +0.0733072065 | 64 |
| 22lattice | 55 | 6941 | 6610 | 926.23 | 8.0000003510 | +0.0542293435 | 64 |
| 35band | 29 | 24731 | 24730 | 926.70 | 6.0000002510 | +0.0661667883 | 64 |
| 35band | 41 | 14811 | 14808 | 927.02 | 7.0000003010 | +0.0733072065 | 64 |
| 35band | 55 | 8861 | 8800 | 926.34 | 8.0000003510 | +0.0542293435 | 64 |
| 35lattice | 29 | 25331 | 25331 | 927.12 | 6.0000002510 | +0.0661667883 | 64 |
| 35lattice | 41 | 14111 | 14106 | 926.98 | 7.0000003010 | +0.0733072065 | 64 |
| 35lattice | 55 | 8091 | 8044 | 926.54 | 8.0000003510 | +0.0542293435 | 64 |
| mixedA | 29 | 35931 | 35927 | 926.32 | 6.0000002510 | +0.0661667883 | 64 |
| mixedA | 41 | 20961 | 20959 | 926.40 | 7.0000003010 | +0.0733072065 | 64 |
| mixedA | 55 | 11161 | 11161 | 925.70 | 8.0000003510 | +0.0542293435 | 64 |
| mixedB | 29 | 31971 | 31970 | 926.61 | 6.0000002510 | +0.0661667883 | 64 |
| mixedB | 41 | 19711 | 19707 | 926.33 | 7.0000003010 | +0.0733072065 | 64 |
| mixedB | 55 | 10971 | 10970 | 926.09 | 8.0000003510 | +0.0542293435 | 64 |
| novel | 29 | 22851 | 22844 | 927.28 | 6.0000002510 | +0.0661667883 | 64 |
| novel | 41 | 12811 | 12804 | 926.71 | 7.0000003010 | +0.0733072065 | 64 |
| novel | 55 | 7591 | 7585 | 926.28 | 8.0000003510 | +0.0542293435 | 64 |
| random | 29 | 18551 | 18551 | 926.83 | 6.1994346680 | +0.2656012053 | 0 |
| random | 41 | 10411 | 10411 | 926.99 | 7.4371102621 | +0.5104171676 | 0 |
| random | 55 | 5441 | 5441 | 927.10 | 8.6558294025 | +0.7100583950 | 0 |
