# V71 — corrected hot-water storage research (experimental, not accepted)

**Current corrected experimental V71:** the canonical [Version 71 notebook](../../submissions/submission-nb%20-%20Version%2071.ipynb), SHA-256 `6157baffd5a6fd5fa46d7160671834e8b180a3236fa0c0f887f8feef4ddea456`, includes the two subsequent review fixes for contradictory measured slew evidence and invalid uncertainty-bound corners. The original controller `e11944fc6b5963f2ae109aec642249a5d5264f34765626df9fb88d6100594b23` is preserved, byte-identical, as [historical e119](experiments/historical_e119/candidate.ipynb). The corrected version retains the physically supported small positive hold and native-target active compensation. It is the intended *new* foundation for future V72/V73 work; existing V72/V73 and learned tank predictor artifacts were constructed against exact historical e119 and must be rebuilt and independently re-evaluated to claim the corrected parent.

**One short, previously exposed actual simulator replay was performed on the corrected SHA; no fresh independent or full 8,640-step evaluation.** Neither earlier historical experiment qualifies for promotion, 10% loss reduction, or a general safety claim, and the corrected notebook is not a validated performance replacement. No broader historical receipt or model result is relabelled as evidence for the corrected SHA.

## Location and reproducibility

The entire V71 research folder now lives in **`Co_Kaggle/g8/other_training/v71/`**.
The standalone canonical notebook remains in `Co_Kaggle/g8/submissions/`;
the original stock shared simulator remains in `Co_Kaggle/g8/rl/common/`.
For migrated commands, historical source paths and frozen evidence, read
[location notes](PATH_RELOCATION.md). Old lock/receipt/builder bytes retain
their original source-path provenance; they do not instruct you to
recreate the former directory in current main.

## Review corrections and targeted evidence

The actual organizer wrapper reproduced both defects in historical e119 with public synthetic five-minute observations and explicitly seeded prior rate histories:

- A stall at 310.5 K after a native 310 K request allowed a new 310.0009765625 K floor hold despite contradictory prior 0.5 K/step cooling evidence. Corrected V71 checks the prior issued command against already-supported directional evidence **before** learning the next sample, drops stale support and issues the native 310 K target. With no outstanding physical surplus, it does not permanently latch a fault. It reacquires fresh causal three-rise/three-fall evidence. With an outstanding surplus, the contradiction is instead sticky and unverified.
- A measured 5 K rate was accepted despite its uncertainty upper corner 5.00006103515625 K being illegal for the active backup transaction. E119 admitted a 310.0020751953125 K hold and then recorded one unprotected active gap on immediate demand. The corrected V71 uses the same finite positive ≤5 K uncertainty domain for learning, admission and backup, rejects the unsupported interval without clipping it, emits native 310 K, and incurs no late active gap.
- A supported interior 2.5/0.5 K rate fixture still admits genuine 310.0009765625 K retention and correctly executes immediate native 350 K service: one compensated active gap, zero unprotected/rejected gaps.

All **15 corrected-notebook organizer tests passed** (8 existing +7 new), including exact old-failure reproduction, fresh evidence, partial-direction support, packed actuation and sticky uncertainty. These are targeted synthetic tests, not a simulator or universal thermal safety proof. See [review methods and limits](provenance/review_patch/README.md), [source diff](provenance/review_patch/storage_optimizer.diff), [regression tests](test_review_patch.py) and [actual review test receipt](provenance/review_patch/tests_receipt.txt).

### Corrected candidate: exposed actual simulator parity

In a fresh closed-loop run of the **already exposed** Denver5 development
case, the corrected actual organizer controller emitted **1,160/1,160
action vectors and rewards exactly matching** the archived e119 sequence
and its three aggregate weighted loss components. The same genuine
optimization remained active: 200 hold ticks in two spells, 12 compensated
active gaps, zero rate-transition contradictions, unverified steps,
unprotected active gaps, rejected transactions or fault latch. The
historical reference was the existing exact e119 trace, not another new
baseline run. See the [aggregate-only receipt](provenance/review_patch/corrected_replay_aggregate.json).
This establishes preservation on this exposed case only, not improvement
or fresh holdout generalization. The earlier full independent result
below still concerns the historical e119/cc602 SHA.

## Historic performance results — e119 and rejected cc602 only

| Scope | V68 | Historical e119 | Rejected cc602 |
|---|---:|---:|---:|
| Exposed Denver5, 1,160 steps local loss | 0.0028289512942 | 0.0028289431620 | 0.0028289039005 |
| Actual physically-accounted whole-run heat proxy change | — | −3.042336 Wh | −19.153661 Wh |
| Exposed strict per-room peak protection | reference | **FAIL**, room20 cold +1 ULP | **FAIL**, rooms14/19 cold +1 ULP |
| Independently locked Denver2 layout4, 8,640 steps local loss | 0.0089876546348 | exactly same | exactly same |
| Independent physical hold spells / actual active gaps | — | 0 / 0 | 0 / 0 |

All three independent 30-day arms completed their locked date strip (January 15–February 14). Action/occupancy/time/reward/delivered-service hashes, full/opening per-room tails, raw numerical trace content and terminal physical inventories match exactly. Both candidates observed three full positive slew samples and **zero** full fall samples, so neither authorized positive retention. This demonstrates abstention, not active optimization generalization. There is no independent energy/carbon improvement. One native float32 temperature ULP is 0.000030517578125 K, a genuine strict-tail increase; do not round it away. The optimizer did activate in earlier exposed Denver5 (e119 two spells, 12 compensated active gaps, zero unprotected/unverified gaps), but its energy savings were extremely small. See [final report and actual paired records](results/independent_denver2/FINAL_READOUT.md) and [full earlier e119 methods](provenance/e119_README.md).

The context variant's larger savings are not a reason to select it: its symmetric mid-band reserve incorrectly uses max of upward/downward comfort slack instead of min, and stale standby budget may exceed current active room reserve. The [exact rejected notebook](experiments/context_cc602/candidate.ipynb), [context source and report](experiments/context_cc602/README.md) and [independent physics review](experiments/physics_audit/README.md) preserve this failure. Existing V68/V70 and historical evidence are unchanged.

## Implementation and reproduction

- [storage_optimizer.py](storage_optimizer.py): corrected conditional small physical surplus, native active/precharge water target, scenario-owned sticky fault state, contiguous non-contradictory slew evidence, one uncertainty domain across admission/backup, and post-packed valve/service checks. A physical state difference cannot be removed instantly on loss of support; uncertainty is explicitly disqualifying. These are stock-model conditional bounds, not a proof of all real thermal trajectories.
- [build.py](build.py) recreates the corrected standalone notebook byte-for-byte from pinned V68; [test_v71.py](test_v71.py) and [test_review_patch.py](test_review_patch.py) are the corrected-version regressions. The original e119 and context release previously verified **8/8 e119 +9/9 context tests** and 40,012 organizer protobuf-native scalar packing comparisons. That historical evidence is not a trial of the corrected version.
- [Historical e119 notebook, exact original source, builder and test helper](experiments/historical_e119/README.md): use this archive to reproduce all previous e119 results, the learned tank diagnostic shadow, and earlier dependent models. The archive is not the selected canonical parent. The exact existing [learned-tank research](research/learned_tank/START_HERE.md) was not changed and is still unqualified, as explained in [parent revision note](research/learned_tank/PARENT_REVISION.md).
- [Original exposed results](results/exposed_denver5/): exact V68/e119/cc602 receipts, shared runner, and [lossless raw evidence](results/exposed_denver5/evidence/transport.json). The nine unique original gzip artifacts (6,584,448 bytes) are restored exactly from six parts (3,009,274 archive bytes), shared native evidence only once. The candidate gzip deltas reconstruct original compressed bytes, not regenerated CSVs.
- [Independent diagnostic](results/independent_denver2/FINAL_READOUT.md): complete exact three-arm receipts, terminal snapshots, physical ledger/decomposition, source/registration and full comparison. All nine full independent raw trace compressed files (37,556,817 bytes) remain in the research compute workspace, not included in this compact GitHub release. The [original final manifest](results/independent_denver2/final_manifest.json) and [raw trace inventory](results/independent_denver2/raw_trace_inventory.json) preserve exact compressed and uncompressed SHA-256, sizes/counts; independent release verified all hashes and reran the comparator to the identical original result. Full numerical row audit requires those exact streams or an independently reproduced compatible historical run; a receipt-only check is not a new simulation.
- [Release provenance](provenance/release_verification.json): 39 original exposed file references checked byte-exact via the [original path mapping](provenance/exposed_package_mapping.json). Readable source and measurements are organized once rather than duplicated.

From repository root, use the actual pinned V68 notebook and compatible Python/NumPy/Gymnasium:
```bash
python Co_Kaggle/g8/other_training/v71/build.py --repo . --out Version71-rebuilt.ipynb
python -m unittest discover -s Co_Kaggle/g8/other_training/v71 -p 'test_*.py' -v
python Co_Kaggle/g8/other_training/v71/results/exposed_denver5/evidence/verify_restore.py --unpack restored-v71-exposed
```

The [historical checkout provenance](results/independent_denver2/historical_helper_provenance.json) identifies the prior source revision `dcde8b1401ed4f2089d5afff256dc84ca5e40df3` and helper hashes required by the frozen independent runner. Reproduce in a separate historical checkout that has matching Data/simulator/helpers; don't recreate old folders in main. See the [registered runner notes](results/independent_denver2/README.md) and portable launch wrapper there. For any replay of the archived evidence, pass `Co_Kaggle/g8/other_training/v71/experiments/historical_e119/candidate.ipynb` explicitly when a runner requires the e119 notebook. For new V72/V73 work use the corrected canonical SHA above, rebuild dependent artifacts, re-register disjoint evaluation, and do not claim historical e119 results as corrected-parent results. No merge or competition submission is part of this research.
