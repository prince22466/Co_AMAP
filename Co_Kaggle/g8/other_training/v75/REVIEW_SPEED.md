# Version 75 — correctness re-review and runtime optimization

The first review ran on December 26. The staged source was lost during an overnight VM restart before publication; on December 27 the four patch modules were reconstructed from the pinned V74 and initial V75 source, independently retested, and integrated. These are fresh results for the reconstructed artifact, not a byte-identical recovery of the previous staging directory.

## Correctness fixes

- `review_fixes.py`: isolate allocation, reset and step `MemoryError` at the optional learned occupancy boundary. Quarantine partial state and retry initialization on the next usable frame. Retain the native controller and its safety authority. This is not a guarantee of recovery from system-wide memory exhaustion.
- Ignore the first two contiguous positive aggregate samples after ordinary closing (possible delayed measurements), but permit after-hours service on the third positive or on a contiguous closed zero-to-positive transition. Reset evidence across invalid readings, clock gaps and duplicates. Existing holiday/weekend/business-hour protection remains. The behavior requires full simulation qualification; this is a targeted routing correction, not an occupancy accuracy claim.

## Runtime changes

| Module | Improvement | Preserved behavior |
| --- | --- | --- |
| `occ_speed.py` | Vectorized FP64 conditioning convolution, diagonal signed-event sums, and bounded-width MAP | Same probability model, original support and memory guards, first-maximum tie ordering. Floating-point reduction order can differ; not universally bitwise identical. |
| `patch_speed.py` | Lazy stateless V23 nominal command; direct finite duplicate-candidate comparisons | Original fallback materializes the nominal command, candidate order and original absolute tolerance retained. |
| `day_prefix.py` | Compute only the 13 used probability rows | Retain full-horizon resource and coverage checks; fast path validates complete immutable finite nonnegative normalized donors, falls back to original for uncertainty. No change to room protection or thermal targets. |

Individual flags: `V75_OCC_SPEED_ENABLED`, `V75_MPC_SPEED_ENABLED`, `V75_DAY_PREFIX_ENABLED`, `V75_REVIEW_FIXES_ENABLED`. The build's `--no-speed` disables the three performance optimizations, leaving the correctness changes active. `--disabled` also disables review changes and original V75 behavior changes for V74 parity. No FP16 storage changes, retraining, or candidate pruning.

## Fresh software verification

35 tests passed, one timing-only test intentionally skipped for combined fixture. The pinned earlier source and integrated test logs are retained, and the new integrated log is `review-integrated-tests.log`. Exact deterministic notebook rebuild, unchanged original frozen occupancy artifacts, unchanged relay, and exact all-disabled V74 gateway actions.

Paired fictional observations through the actual organizer PolicyAgent (relay stubbed); no physics simulation:

| Rooms / people | Decisions | No-speed ms/call | Optimized ms/call | Speedup |
| --- | ---: | ---: | ---: | ---: |
| 4 / 12 | 1,152 | 3.541 | 2.995 | 1.18× |
| 8 / 40 | 576 | 6.347 | 3.886 | 1.63× |
| 16 / 80 | 240 | 20.958 | 11.493 | 1.82× |

All 1,968 paired entire emitted actions and reported learned support diagnostics matched exactly. These fixtures include invalid room readings. Additional standalone tests: 576 exact gateway decisions for lazy nominal (579→6 nominal calls); 96 paired synthetic backend frames with support/admission/MAP parity, maximum numerical output delta 1.60e-14; isolated large prefix fixture 8.786→1.225 ms, with exact prefix and legacy fallback checks.

| Receipt | Scope |
| --- | --- |
| [combined-speed-results.json](combined-speed-results.json) | Fresh paired gateway benchmark |
| [review-integrated-tests.log](review-integrated-tests.log) | Full software regression suite |
| [occ_speed_results.json](occ_speed_results.json) | Backend kernel experiment |
| [mpc-speed-tests.log](mpc-speed-tests.log) | Candidate and gateway parity |
| [day-prefix-tests.log](day-prefix-tests.log) | Prefix tests and isolated timing |

The user reported V74 took over nine hours in hosted evaluation. The new measurements are controller fixtures only; neither simulator runtime nor server overhead, plant snapshot/rollback cost, networking, scheduling or hosted total was measured. Do not extrapolate 1.82× to total notebook runtime. Next, instrument full callback time including discarded dispatch attempts, simulator and relay time, then compare paired 30-day scenarios and hosted elapsed time with frozen configuration.

## Reproduce

From repository root, use the commands in README. For the new tests that individually patch original V75, fetch the exact pre-review notebook from commit `d43a23ad9fcccfa4a030b301b79c5c17fff3e579` (SHA-256 `c2e84fc173b68c4aace3c15f0520339af7e9510d7e44b44ea84c0d129e3d29db`):

```sh
git show 'd43a23ad9fcccfa4a030b301b79c5c17fff3e579:Co_Kaggle/g8/submissions/submission-nb - Version 75.ipynb' > /tmp/version75-original.ipynb
export V75_BASE_NOTEBOOK=/tmp/version75-original.ipynb V75_PREFIX_BASE=/tmp/version75-original.ipynb
python "$PKG/build_notebook.py" --parent "$V74" --out /tmp/version75-nospeed.ipynb --no-speed
(cd "$PKG" && python -m unittest discover -s . -p 'test_*.py' -v)
(cd "$PKG" && python benchmark_combined.py /tmp/version75-nospeed.ipynb "$V75" --out /tmp/v75-speed-results.json)
```

The acceptance plan is unchanged. No new physical or hosted evaluation loss and no leaderboard improvement claim.
