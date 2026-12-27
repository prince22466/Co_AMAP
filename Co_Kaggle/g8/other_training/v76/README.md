# Version 76 — retained-tank snapshot allocation safeguard

**Current release:** the standalone notebook now includes the behavior-preserving runtime optimization described in [runtime/FINAL_REPORT.md](runtime/FINAL_REPORT.md). In local paired physical tests it reproduced all 15,840 V76 actions, observations and rewards exactly; controller time decreased 1.83× and pooled wall time 13.0%. Hosted runtime has not been tested. The instructions below reproduce the original snapshot-only V76 comparator, not the optimized release. See the runtime report for the two-stage rebuild.

**Original snapshot-only scope:** a correctness-only successor to V75. The existing V75 notebook, source, model and results remain unchanged.

Parent: exact merged V75, [PR #312](https://github.com/prince22466/Co_AMAP/pull/312), commit `249d6f3feea0ed452588166f8b8885c8940e8bac`, notebook SHA-256 `e30dc71595dc5bde54393805da4ecba9bed0ff68d9117ac6be37706a25f7416b`.

## Problem and correction

V75's V71-derived hot-water tank transaction snapshots the actor and makes a virtual tank observation before dispatch when a supported retained-temperature surplus exists. The optional learned occupancy allocation safeguards did not cover this outer transaction. If a Python `MemoryError` occurred during the snapshot or the virtual observation allocation, no controller action was emitted. Both conditions were reproduced through the organizer gateway with explicitly injected faults and a seeded supported-surplus state; this does not establish that a real Kaggle run experienced an OOM.

V76 commits the snapshot and virtual frame only after both allocations succeed. A failure releases temporary objects, leaves the original measured observation in place, and follows the existing no-snapshot path: latch the unverified storage reference, drop storage support, and make exactly one legal real-measurement dispatch. Healthy storage transactions and normal post-dispatch rollback ordering are unchanged. The independent `V76_SNAPSHOT_GUARD_ENABLED` switch allows fault-injection ablation without toggling V75's other safeguards.

No change to the model weights, vacancy logic, room recovery, candidate generation, scoring, hardware limits, or speed optimizations. This does not claim recovery from a process-wide OOM kill, missed signal, or any unrelated allocation failure.

## Verification

- Seven focused tests passed: both injected failures escape V75 but are handled by V76; actual supported virtual dispatch with no fault; exact normal and rejected-transaction rollback parity; independent disable; deterministic build and unchanged frozen payloads, notebook metadata and relay.
- **1,968/1,968** paired ordinary gateway calls emitted exactly the same actions, with no learned-support diagnostic differences (fictional inputs, 4/8/16 rooms). The measured per-callback latency was essentially the same; V76 is not a speed improvement.
- 29 inherited V75 regression tests passed against V76; one timing-only test intentionally skipped (see receipt).

All evaluation is engineering-level and uses fictional observations, not the physical simulator or private test data. No new score or hosted runtime is claimed. No submission or merge was performed.

## Reproduce

From repository root, with the organizer's Python dependencies (including numpy and gymnasium):

```sh
PKG=Co_Kaggle/g8/other_training/v76
V75="$PWD/Co_Kaggle/g8/submissions/submission-nb - Version 75.ipynb"
V76=/tmp/version76-check.ipynb
python "$PKG/build_notebook.py" --parent "$V75" --out "$V76"
export CO_AMAP_REPO="$PWD" V75_PUBLISHED_NOTEBOOK="$V75" V76_NOTEBOOK="$V76"
(cd "$PKG" && python -m unittest -v test_snapshot test_static)
python Co_Kaggle/g8/other_training/v75/benchmark_combined.py "$V75" "$V76" --out /tmp/v76-parity.json
```

The V75 paired benchmark helper uses a relay stub to exercise the actual organizer PolicyAgent. Its `slow` and `fast` fields refer to the first and second notebook arguments, respectively; this comparison is healthy-path parity rather than a speed target. See `healthy-parity.json` for the retitled aggregate receipt.
