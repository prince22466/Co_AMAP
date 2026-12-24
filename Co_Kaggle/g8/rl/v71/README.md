# V71 — bounded physical hot-water storage research (not accepted)

**Selected experimental development parent:** exact conservative e119 standalone [Version 71 notebook](../../submissions/submission-nb%20-%20Version%2071.ipynb), SHA-256 `e11944fc6b5963f2ae109aec642249a5d5264f34765626df9fb88d6100594b23`. V71 preserves genuine small standby sensible-heat optimization rather than rolling back to V68. It repairs the reviewed V70 guard, reset, elapsed-time and represented-actuation defects using conditional stock-physical bounds. **Neither V71 experiment qualifies for promotion, 10% loss reduction, or a general safety claim.** The rejected contextual variant is separately retained, not the default.

## Complete results

| Scope | V68 | Selected e119 | Rejected cc602 |
|---|---:|---:|---:|
| Exposed Denver5, 1,160 steps local loss | 0.0028289512942 | 0.0028289431620 | 0.0028289039005 |
| Actual physically-accounted whole-run heat proxy change | — | −3.042336 Wh | −19.153661 Wh |
| Exposed strict per-room peak protection | reference | **FAIL**, room20 cold +1 ULP | **FAIL**, rooms14/19 cold +1 ULP |
| Independently locked Denver2 layout4, 8,640 steps local loss | 0.0089876546348 | exactly same | exactly same |
| Independent physical hold spells / actual active gaps | — | 0 / 0 | 0 / 0 |

All three independent 30-day arms completed their locked date strip (January 15–February 14). Action/occupancy/time/reward/delivered-service hashes, full/opening per-room tails, raw numerical trace content and terminal physical inventories match exactly. Both candidates observed three full positive slew samples and **zero** full fall samples, so neither authorized positive retention. This demonstrates abstention, not active optimization generalization. There is no independent energy/carbon improvement. One native float32 temperature ULP is 0.000030517578125 K, a genuine strict-tail increase; do not round it away. The optimizer did activate in earlier exposed Denver5 (e119 two spells, 12 compensated active gaps, zero unprotected/unverified gaps), but its energy savings were extremely small. See [final report and actual paired records](results/independent_denver2/FINAL_READOUT.md) and [full earlier e119 methods](provenance/e119_README.md).

The context variant's larger savings are not a reason to select it: its symmetric mid-band reserve incorrectly uses max of upward/downward comfort slack instead of min, and stale standby budget may exceed current active room reserve. The [exact rejected notebook](experiments/context_cc602/candidate.ipynb), [context source and report](experiments/context_cc602/README.md) and [independent physics review](experiments/physics_audit/README.md) preserve this failure. All existing V68/V70/main files remain unchanged.

## Implementation and reproduction

- [storage_optimizer.py](storage_optimizer.py): conditional small physical surplus, native active/precharge water target, scenario-owned sticky fault state, contiguous valid slew evidence and post-packed valve/service checks. A physical state difference cannot be removed instantly on loss of support; uncertainty is explicitly disqualifying. These are stock-model conditional bounds, not a proof of all real thermal trajectories.
- [build.py](build.py) recreates the selected standalone notebook from the pinned V68 source; [test_v71.py](test_v71.py) covers focused adapter regressions. Independent release reproduced both exact notebook bytes and **8/8 e119 +9/9 context unit tests**. Review also verified 40,012 actual organizer protobuf-native scalar packing comparisons; that verifies packing, not delivered physical service safety.
- [Original exposed results](results/exposed_denver5/): exact V68/e119/cc602 receipts, shared runner, and [lossless raw evidence](results/exposed_denver5/evidence/transport.json). The nine unique original gzip artifacts (6,584,448 bytes) are restored exactly from six parts (3,009,274 archive bytes), shared native evidence only once. The candidate gzip deltas reconstruct original compressed bytes, not regenerated CSVs.
- [Independent diagnostic](results/independent_denver2/FINAL_READOUT.md): complete exact three-arm receipts, terminal snapshots, physical ledger/decomposition, source/registration and full comparison. All nine full independent raw trace compressed files (37,556,817 bytes) remain in the research compute workspace, not included in this compact GitHub release. The [original final manifest](results/independent_denver2/final_manifest.json) and [raw trace inventory](results/independent_denver2/raw_trace_inventory.json) preserve exact compressed and uncompressed SHA-256, sizes/counts; independent release verified all hashes and reran the comparator to the identical original result. Full numerical row audit requires those exact streams or an independently reproduced compatible historical run; a receipt-only check is not a new simulation.
- [Release provenance](provenance/release_verification.json): 39 original exposed file references checked byte-exact via the [original path mapping](provenance/exposed_package_mapping.json). Readable source and measurements are organized once rather than duplicated.

From repository root, use the actual pinned V68 notebook and compatible Python/NumPy/Gymnasium:
```bash
python Co_Kaggle/g8/rl/v71/build.py --repo . --out Version71-rebuilt.ipynb
python -m unittest discover -s Co_Kaggle/g8/rl/v71 -p test_v71.py -v
python Co_Kaggle/g8/rl/v71/results/exposed_denver5/evidence/verify_restore.py --unpack restored-v71-exposed
```

The [historical checkout provenance](results/independent_denver2/historical_helper_provenance.json) identifies the prior source revision `dcde8b1401ed4f2089d5afff256dc84ca5e40df3` and helper hashes required by the frozen independent runner. Reproduce in a separate historical checkout that has matching Data/simulator/helpers; don't recreate old folders in main. See the [registered runner notes](results/independent_denver2/README.md) and portable launch wrapper there. A new V72 occupancy or V73 behavior experiment may use this exact selected V71 notebook as a provisional experimental foundation, not as an accepted baseline or an exemption from independent evaluation. No merge or competition submission is part of this research.
