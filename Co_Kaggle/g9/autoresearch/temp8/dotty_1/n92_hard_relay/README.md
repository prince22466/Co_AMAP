# n91 signed full-unit relay (n92 gated)

Use the exact owned `cycle4_structured_91.csv` (10.00946667932014; SHA-256 `c70c04627d197f5043de783ea3f4401f72613436d9bab23ace70191d2202f92b`). Five zero-based movers (7,45,67,70,72) carry pressure across three or more intended core boundaries. Preserve **all 91 true unit squares** at every modeled phase; no continuous collision-free path is claimed. Gate windows physically ramp over five phases. The original optimistic west displacement of 70 was rejected: that square starts against the left wall, so the actual test uses an inboard east transfer with 23/64 and other nearby supports. A development trace using the invalid outward direction is not an experiment or negative result.

Three plans compare assigning eight mobile supports to alternate return sites against no explicit support assignment, with identical gate windows and optimizer budget. For 7 and 72, distinct plans try observed individual 80-release slots, not a simultaneous compatibility assumption. The objective uses true unit-square SAT gaps and analytic full-polygon **slab area** loads (including sloping chord portions); independent rotated-polygon breakpoints measure true peak chord loads throughout. The slab-gradient directional check had error below 2.8e-8.

## Result

| Outcome | Exact n91 side | Old cores erased | Full polygon peaks x/y |
|---|---:|---:|---:|
| Best hard relay (plan 2) | 10.13477995470299 | 3 | 10.0921045143 / 9.9866979660 |
| Best same-gate/no-handoff control | 10.045000783418988 | 0 | 10.0086003127 / 10.0011638494 |
| Four-core relay example | 11.050888109132211 | 4 | 10.0138525384 / 10.0158701112 |

All eleven archived wall-aware physical CSVs pass all four pinned-v20 parsers from saved bytes. Relay and control never beat the source or side 10. Raw full-speed handoffs recreated much larger exact polygon peaks. No n92 or Kaggle action.

Independent explicit-polygon checks show the three prescribed 7/72 landings conflict by .229–.690, even when other squares are not tested. Among the still-held donor shapes, 24 and 71 also obstruct some plans. To test whether releasing those additional supports suffices, build the separate finite inboard catalog: 140 diverse center/angle options per designated mover, each independently sampled to erase its assigned source core. A generous SAT guard and exact finite bitset compatibility check close after 133 branches. **None of 19,600 45×72 combinations is compatible**, even with the whole non-mover complement ignored. This is a finite-bank result, not a continuous packing impossibility, and a reason to stop this signed relay rather than polish the overfull material.

## Replay

From the G9 project root:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
A=n92_hard_relay_replay
M=autoresearch.temp8.dotty_1.n92_hard_relay
python -Wignore -m "$M.relay" autoresearch/temp8/dotty_1/n92_collective "$A/wallaware_run"
python -Wignore -m "$M.audit" autoresearch/temp8/dotty_1/n92_collective "$A/wallaware_run" "$A/physical_audit"
python -Wignore -m "$M.joint" autoresearch/temp8/dotty_1/n92_collective "$A/finite_run"
python -Wignore -m autoresearch.temp8.dotty_1.target318.witness_audit "$A/wallaware_run"
```

Measured 5.838s main wall time (two workers), .938s finite audit. Wall-aware receipt `369eb7a6830d794186fb6e893bf1fd388a7be153081364cf80fb8da7a6dadbfd`; saved-byte audit `ebcc40fe7731acc66f48e7babd5f7d8517f2028a08a6af72aac146d9352576a0`; explicit-polygon audit `02dce5181b1ccb01f8ee26a305dc31b380119f224fbd4c694bab3ab698cf0279`; finite compatibility `a7b9476f3b12ec5d4586c07586a27fccaab6fc5d4a9c777f16a0b54524c2a44d`.

Large JSON reports are archived as `*.json.gz`; decompress with `gzip -dk` or regenerate with the replay commands.
