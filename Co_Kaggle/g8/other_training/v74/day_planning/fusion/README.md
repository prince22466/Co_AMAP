# Fusion: actual recovery timing × V72 room-specific opening planner

**Strongest single-file research notebook:** [pooled research notebook](pooled_deadline/pooled_research.ipynb) (SHA-256 `57a6995178809bb1d23f026affe0fd085c44c878d02981ae35ae5fac6f7e6934`). This is not a qualified competition submission, and is intentionally not installed as a canonical submission notebook.

## Structure

1. V72's existing causal occupancy model constructs room-count distributions from prior completed daily trajectories, public headcount, room sensor evidence, and the current-day prefix. The added day planner extends the posterior mixture across the remaining day and estimates an individual first-arrival cumulative distribution; it recomputes from new observations. Forecasts are not truth and are not multiplied across slots as independent events.
2. The pooled recovery model estimates multihorizon unforced room temperature response and retains a plausible building first-arrival interval. It uses six generated-schedule FIT buildings for fitting, three distinct randomized-schedule FIT buildings for uncertainty calibration. The public history prior uses 84 completed prior weekdays; there is no runtime climate-name lookup, true future occupancy, or true future weather. The forecast matches actual delayed observation/action timing.
3. Room-specific first-arrival probability × physical recovery-time estimates produces graded thermal requests near likely opening. The rolling interval supplies conservative whole-building readiness, including low-ranked rooms. This is a receding plan, not a proven globally optimal 24-hour schedule. Actuator dispatch, V71 tank transaction, native legal bounds and emergency protection remain in the base.
4. Earlier whole-climate-excluded recovery models were selected by test orchestration for diagnostic transfer evidence; the final pooled artifact is ONE exact notebook using the same parameters for all buildings. Used training/calibration cases and generated occupancy are not independent generalization evidence.

## Verified actual simulator results

Each of the first three fusion experiments uses four known FIT cases × 2,592 decisions. Each candidate runs with its own closed-loop history. The final fixed single-file experiment uses nine × 2,592 = 23,328 actual calls.

| Experiment | Loss vs exact V73 | E | C | D | New occupied >2 K crossings | Status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Cross-fit point timing × V72 event | −4.3893% | +0.4345% | +0.3772% | −27.8673% | 1 | fail |
| Cross-fit post-public-opening-only × event | −4.4824% | +0.3713% | +0.3190% | −28.1213% | 0 | fail |
| Cross-fit rolling interval × explicit room deadline | −12.7960% | +1.1187% | +1.3128% | −81.5511% | 0 | fail |
| **Single pooled interval × explicit V72 room deadline, nine cases** | **−14.3672%** | **+0.7782%** | **+1.0795%** | **−79.2851%** | **0** | **fail** |

Different panels are noted; do not compare a nine-case mean directly to the four-case mean as a matched ablation. The single pooled model's same four-case result vs V73 is −12.4252% total loss. The nine-case exact V73 comparator: 0.00865671164427 → 0.00741298561435 mean loss, 8,080 actual changed actions including feedback, eight cases with lower loss, no new >2 K or >5 K crossings, **146** strict tail-metric failures, zero of nine pass all E/C/D and tail gates. First-hour person-degree-minutes 3,908.06→642.23, a real physical opening improvement. Generated variable-arrival six-case loss −16.4163%; stock-randomized three-case loss −0.6065%. The pooled FIT result exceeds the weighted 10% goal but not the full resource/comfort conditions and is not an untouched holdout.

Against exact prior R3 on all nine cases the pooled fusion improves loss −12.8044%, D−77.1514%, E+0.7648%, C+1.1122%, 98 strict tail failures; compared with cross-fit rolling interval it improves loss a further −0.1836%, E−0.0601%, C−0.1240%, D−1.9639% but does not pass all strict room gates. The cross-fit primary interval×deadline fusion improves the isolated interval by −0.8255% L with E/C slightly higher. Fusion does not make all other experiments positive.

The original point timing fusion introduced a new >2 K excursion in Phoenix05 at t601 (08:05, occupied room_3, 298.272 K native vs 299.152 K candidate with upper bound 297 K). Exact isolated pre-only recovery also reproduced that temperature. Removing its pre-public-opening override restored baseline at that matched event; the post-only fusion and interval variants have no new severe crossings. This is a causal mechanism ablation, not a room-specific exception.

## Reproduction and privacy

Pooled build uses exact [pooled recovery research notebook](../recovery/models/pooled_interval_research.ipynb) and exact [room deadline overlay](../room_planning/deadline_room_policy.py). Rebuild:

```sh
python build_pooled_fusion.py --recovery ../recovery/models/pooled_interval_research.ipynb \
  --room-overlay ../room_planning/deadline_room_policy.py --out pooled_deadline/pooled_research.ipynb
```

Check the output SHA against pooled_deadline/pooled.build.json. The benchmark_nine.py is the existing validated joint benchmark with the nine-case allowlist. It requires the earlier benchmark support modules, protocols, authorized prior FIT index and compatible local simulator. Use the same CLI (--notebook --pin --repo --fit-index --v71 --v72 --arm v74 --case --out). Use summarize_pooled.py for all-nine matched V73, R3 and cross-fit interval receipts. The other fusion builders reproduce exact experiment-specific pins; see each protocol and build JSON. Source and aggregate results only, no raw trajectories or future occupancy tapes.
