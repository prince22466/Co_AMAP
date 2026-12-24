# Completed locked V70 evaluation — target not met

**Decision: do not promote V70.** The immutable standalone boiler-retention candidate improved the equal-case mean local loss by only **0.47175%** versus both V67 and V68. The required 10% reduction and the strict occupied-room safety gate both failed. No private Kaggle score or official leaderboard improvement has been measured.

The four predeclared, independent public-simulator pairs are complete: two held-out building layouts crossed with two held-out station cities, 8,640 control decisions per episode (30 days). All 34,560 V67 shadow decisions exactly matched V68, so separate V67 plant replays were unnecessary. All eight scored trajectories have matching exogenous occupancy/time hashes within each pair, and all eight per-step trace audits pass. These are local public scenarios, not the competition's hidden test. Simulator dependency differences documented in [environment.json](../environment.json) remain relevant. The documented 8,640-step scoring horizon is used, not a claim about a remote gateway issuing no additional stop command.

## Paired outcomes

| Held-out public case | V67 = V68 loss | V70 loss | Relative reduction | Raw energy delta (kWh) | Occupied safety |
|---|---:|---:|---:|---:|---|
| Denver 3, layout 5 | 0.003268845847 | 0.003212060491 | 1.73717% | −278.260 | Fail |
| Singapore 7, layout 8 | 0.005238550120 | 0.005238550120 | 0.00000% | 0 | Exact no-op |
| Singapore 4, layout 5 | 0.005293770356 | 0.005293770356 | 0.00000% | 0 | Exact no-op |
| Denver 6, layout 8 | 0.003120436951 | 0.003097393838 | 0.73846% | −41.280 | Pass |
| **Equal-case mean** | **0.004230400819** | **0.004210443701** | **0.47175%** | **−79.885** | **Fail** |

The target score for this panel was **≤0.003807360737**. The aggregate energy-cost term fell 0.1553%, carbon 1.1412%, weighted discomfort 1.2734%, and raw gas plus electricity 0.8682%. Energy cost, carbon, overall discomfort and individual-case weighted discomfort checks all pass, but these averages do not excuse worse room-level extremes.

### Why the target was missed

- Both Singapore cases are exact no-ops, including complete emitted-action hashes, thermal endpoints and reward decomposition. They account for 62.24% of native panel loss. With these cases unchanged, the two Denver cases would need a 26.48% combined loss reduction to reach the overall 10% target, versus 1.249% measured.
- On Denver layout 5, occupied cold room-steps fell 46 but hot steps increased 6. The maximum cold miss rose **0.132843 K**, including during the opening-hour windows; maximum hot miss rose **0.126984 K** overall. The opening-hour hot count rose one. Weighted discomfort nevertheless decreased, illustrating why aggregate comfort alone is not an adequate safety gate.
- On Denver layout 8, room tails passed and neither Denver case finished with less stored tank energy: layout 5 finished at 350 K in both controllers, while layout 8's native tank ended at 310 K versus V70's 350 K (+69.667 kWh stored). This rules out drawing down terminal tank inventory as the source of the reported fuel savings; it is not proof of no other future rebound.
- Relative to V68, there were 4,692 changed command vectors in Denver layout 5 and 5,477 in layout 8, and none on Singapore. These counts include later closed-loop divergence, not just direct retention activations.

The baseline and finished candidate are frozen, with no tuning on this independent panel. Further research would need a fresh evaluation split; do not lower or remove the room-tail gate to make this result pass.

## Evidence and offline reproduction

- [Actual comparison and eight trace audit receipts](comparison.json)
- [Condensed machine-readable readout](final_readout.json)
- [All completed case directories and comparison SHA](complete.json)
- [Exact raw file hashes and sizes](manifest.json)
- [Independent release re-verification receipt](verification.json)
- [Queue plan](queue_plan.json), [lane extension](lane_extension_plan.json) and [last-lane release](last_lane_schedule.json). Scheduler changes accepted only completed-pair/file ownership signals; no candidate, score, gate, panel or simulator code was changed. The actual execution freeze is [here](../execution_freeze.json).

Each case contains both 8,640-step compressed measurement traces, source/occupancy/action/score digests, raw meter totals, occupied room extremes, and terminal thermal inventory. Terminal-vs67 equals terminal-vs68 because of the certified shadow action parity. The low-level traces store per-step action hashes and aggregate scorer/room fields, not complete private room occupancy arrays. Occupancy and meter totals from the original capture are checked/reconciled, not reconstructed from data absent in the trace.

From this directory, verify all artifact hashes and regenerate the entire comparison and final readout without running a new simulator episode:

```sh
python verify_results.py
```

The script verifies the freeze, environment/panel/scheduler/runner identities and every exact original evidence file, re-runs the eight trace audits and rebuilds the comparison, both baseline terminal-comparisons per case, and final readout byte-for-byte. The archived comparison digest is `6ad6cd5aa5a4bf4fa04d8a8ceef4dc41d94d80e156b9805a523dcb70453736df`. The unmodified V70 notebook digest is `1a63ce295a4a9a41f2880a28674c20954d375a831700ab4d4e6b9f0d060313ce`.
