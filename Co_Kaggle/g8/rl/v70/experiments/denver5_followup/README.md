# Denver5 follow-up: precharge safety and service rejoin

**The original locked V70 still failed its 10% target.** The original submission notebook and its complete evaluation are unchanged. The separate, selected [experimental rejoin correction](rejoin/candidate.ipynb) repairs both reported original Denver regressions on their complete, already exposed 8,640-step episode. Its exact bytes are frozen at SHA-256 `69eee3aa33b3dd4d8e6f08dd969985b120d6deae8614c63235abf5442d9ac7d1`; [correction freeze](correction_freeze.json). This is not a new official submission, and fresh independent acceptance is pending.

## What was tried

| Experimental arm | Tested notebook hash prefix | Observed outcome |
|---|---|---|
| [Service equivalence](service_equivalence/README.md) | d2dad176… | Rejected: full exposed Denver5 loss fell 1.2531% versus V67/V68, but hot-tail repair did not cure cold nonregression and weighted discomfort rose 15.68%; higher loss than original frozen V70. |
| [Strict observed full-precharge evidence](strict_precharge/README.md) | 8acf2b76… | Safe but no gain: exact V68 action equality on Atlanta 1,152 and Denver5 4,370 steps, zero holds; 157 denied economic proposals in each. |
| [Bounded standby / exact precharge rejoin](rejoin_full/README.md) | 69eee3aa… | Atlanta 1,152 steps: 7.63518% lower loss. Reopened Denver5 4,370 steps: 0.124956% lower. **Complete Denver5 8,640 steps: 0.1711523% lower** and both prior comfort regressions repaired. Selected only as the experimental correction. |

The rejoin arm preserves the original storage-economic decision but bounds retained heat by available evidence of natural precharge lead and physical slew. It defers post-retention full precharge while the stored tank is warmer than the planning-only native reference and zero flow continues. Native positive-valve service should resume only after the actual tank rejoins the virtual native state; counter-evidence disables further retention and records a diagnostic failure. No building/city/room identity, future demand or evaluator-only label is used. This is a conservative adaptive physical controller, not an RL model or trained vacancy classifier.

## Complete exposed Denver5 outcome

| Metric | V67 = V68 | Original V70 | Experimental correction |
|---|---:|---:|---:|
| Mean loss | .0032688458474 | .0032120604910 | .0032632511417 |
| Relative loss reduction vs native | — | 1.73717% | **0.1711523%** |
| Worst occupied cold miss, K | 1.318176 | 1.451019 | **1.318176** |
| Worst occupied hot miss, K | .752014 | .878998 | **.752014** |
| Cold/hot occupied room-steps | 734 / 603 | 688 / 609 | **734 / 603** |

The correction is deliberately more conservative than the unsafe original V70 (1.5937% higher loss on this case). Weighted energy cost −0.142769%, carbon −0.189293%, discomfort exactly native; purchased gas −29.625412 kWh and every modeled electric meter exactly native. Initial and final sensible CV/slab/tank inventory match native. **Every one of 8,640 weighted discomfort and aggregate room-tail records** matches V68 exactly; full-horizon per-room peaks/counts and the global opening-hour gate also match. All 79 room metrics match where measured in the full-horizon summaries; historical full per-room opening-hour detail was not archived, so its independent parity is established only on the 4,370-step prefix. No active service gap, unsupported reference or inverse fallback was recorded. Three observed rejoin returns to service had actual and reference tank temperatures equal. The physical prefix witness directly confirms native temperatures at both original regression steps, t1011 and t4320.

The complete [comparison](rejoin_full/denver-full-comparison.json) and independent [8,640-row audit](rejoin_full/full-row-verification.json) are separate from the [original failed 30-day locked panel](../../benchmark/locked_panel_v1/README.md) and [causal diagnosis](../denver5_diagnosis/README.md). These safety repairs on an exposed case do **not** satisfy the required 10% improvement or show broad generalization.

## Exact evidence and reproduction

Four exact original research archives are losslessly retained in `packages/` as hash-verified parts. Their [manifest](manifest.json) pins every original file. Human-readable sources, result narratives and metric receipts remain directly visible. Full raw traces and the exact intermediate notebook copies are in the original packages, not duplicated in the submission directory.

[Verification receipt](verification.json) reenacts three notebook builds, all 25 pure tests, and six original comparison/physical-witness analyses byte-for-byte; additionally reconciles the complete service and rejoin traces and four strict/rejoin prefix action lists, scores and tails independently. The selected standalone notebook is also checked against the exact rebuilt V70 rejoin bytes and the original submission against its frozen hash.

From this directory, in the pinned local Python 3.12 environment with NumPy and the public simulator inputs:
```bash
python verify_followup.py --repo /path/to/Co_AMAP
```
This automatically extracts only the required native Atlanta and Denver comparator records from existing evidence archives into a temporary directory, reconstructs the original diagnostic packages, and verifies exact source identities. It neither runs the simulator nor writes any new notebook to the repository. Historic path examples in original research reports describe their original runs; the verifier uses the provided repository and prior archived evidence rather than a particular machine's scratch folders.

## Independent acceptance now underway

The separately frozen [fresh validation protocol](fresh_validation/ACCEPTANCE.md), [actual execution lock](fresh_validation/execution_freeze.json), [fixed queue](fresh_validation/queue_plan.json), and [runner verification](fresh_validation/VERIFICATION.md) are included. The selected candidate's exact bytes were confirmed before starting all four fresh stock 30-day pair/date cases plus the separately required hot-dry stress case. These combinations and dates are fresh for this correction; layout and station identities are reused, so this is not a claim of entirely unseen buildings or private competition validity. No partial independent scores are published in this update.
