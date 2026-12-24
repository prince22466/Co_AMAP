# FINAL INDEPENDENT ACCEPTANCE FAILED — research only, do not promote

The exact separate corrected standby-rejoin notebook (SHA-256 `69eee3aa33b3dd4d8e6f08dd969985b120d6deae8614c63235abf5442d9ac7d1`) failed the predeclared goal. Both it and the original frozen Version 70 remain experiments. This is a complete fresh local 30-day panel, not the earlier exposed Denver5 prefix or an official leaderboard score.

## Four primary cases, 8,640 steps each, equal scenario weighting

| Metric | V67 = V68 | Rejoin candidate | Change |
|---|---:|---:|---:|
| Loss | 0.0078230828248 | 0.0078106417647 | −0.159030% |
| Weighted energy cost | 0.0030146814873 | 0.0030109913662 | −0.122405% |
| Weighted carbon | 0.0046101628701 | 0.0045991423054 | −0.239049% |
| Weighted discomfort | 0.0001982384705 | 0.0002005080955 | **+1.144896%** |

The 10% acceptance ceiling is 0.00704077454234. The loss target, aggregate and per-case discomfort, strict global/opening room tails and stronger per-room peak gate **FAIL**. Weighted energy and carbon both decrease, but the joint criterion is not met. Across the four primary cases raw modeled gas fell 218.277951 kWh and electricity increased 0.796730 kWh, total −217.481221 kWh (−0.334205%). Raw modeled energy is not the weighted score.

| Locked scenario | Native loss | Candidate loss | Reduction | Critical result |
|---|---:|---:|---:|---|
| building_train_1/denver_7 | 0.001694179655 | 0.001669071015 | 1.48205% | 9 active-service gaps, max 4.999451 K; +18 occupied cold steps; worst cold exceedance +0.138397 K |
| building_train_5/phoenix_1 | 0.002046048136 | 0.002021392535 | 1.20504% | 5 active-service gaps, max 12.499695 K; opening worst cold +0.014404 K |
| building_train_8/fairbanks_8 | 0.021046618652 | 0.021046618652 | 0% | exact no-op |
| building_train_4/singapore_3 | 0.006505484856 | 0.006505484856 | 0% | exact no-op |

Separate hot-dry stress (building_train_8/phoenix_4) was exact no-op at 0.009361526993, passing its no-regression criterion. It is not counted in the primary mean and does not rescue the failed primary gate.

The formerly successful exposed Denver5 correction did not preserve service in two new cases. Do not tune against these released acceptance outcomes or claim the tested notebook generalizes to all buildings. The registered scenarios/date pairs were fresh relative to this research yet used previously available layouts/weather stations. The local execution environment has documented package-pin and termination caveats, and the score is local-only.

## Verified artifacts and reproduction

- [Completion verdict](complete.json), [exact readable final readout](final_readout.json), [independent release verification](release-verification.json).
- Exact primary detailed comparison stored losslessly as [holdout-comparison.json.gz](holdout-comparison.json.gz), with original uncompressed SHA-256 `5527081bcb02f974156f528dec5df1706fb642527c2a340236f06f8f8aa076bb`. [Stress comparison](stress-comparison.json) remains exact JSON.
- All ten actual episode receipts, terminal inventory and paired terminal comparisons are individually visible under holdout-1…4 and stress-1. V67 shadows matched typed V68 command bytes on all 34,560 primary steps and 8,640 stress steps; there is no separate V67 trajectory when exact parity is established.
- The [registered plan](queue_plan.json), [original frozen protocol](../ACCEPTANCE.md), [pinned execution source/runner](../execution_freeze.json) and [full harness](../README.md) remain immutable. The actual fresh queue completed all prescribed cells with no score-based pruning, no retuning.
- Independent initial evaluator audits reconciled **69,120 scored rows** and **3,490,560 actual room/service rows** in the primary panel; stress adds **17,280 scored rows**, **518,400 room/service rows**. Release verification rescored every main trace, independently repeated the receipt aggregation and exact readout and verified each room trace's uncompressed SHA against the full independent room/service audit.
- **Raw trace bytes (20 compressed files, 102,607,820 bytes) are retained locally and are not uploaded in this evidence commit.** Exact compressed/uncompressed hashes, sizes and counts are in [raw trace inventory](raw-trace-inventory.json). Full paired summaries, independent per-room peaks/violation counts/timestamps, service and exogenous parity reports and meters are published. Raw traces are essential for a fresh independent row-level audit; they are not replaced by these receipt summaries.

To verify this published evidence offline without new simulation or raw traces:

```bash
python verify_report.py
# Optional: verify separately supplied exact raw trace files against both hash layers.
python verify_report.py --raw-root /path/to/complete/original/raw-results
```

The optional raw-root mode is hash-only. With all exact raw files and original receipts restored, the pre-existing frozen `../compare.py` and `../room_audit.py` can recompute full numerical row audits. No fresh simulation or tuning is needed. This publication changes no notebook and makes no promotion, merge or submission recommendation.
