# P4 experiment archive

Start with the [README](README.md) for the selected Run 2 controller. These are local simulator experiments, not Kaggle submissions.

## Run 1: guarded supply-air reduction only

Run 1 leaves V23’s internal cooling target alone. It searches a finite set of fixed supply-air offsets, some with the same 0.5 K heating guard. The full option scores seven configurations on 20 training cases. The compact option compares four on five cases; it reuses matching V23 and fixed −1 K rows from the [training fixture](fixtures/pilot_train_864.json). The compact screen selected **−2 K with the guard** by mean training loss.

| Controller | Building 5 validation | Building 8 test |
|---|---:|---:|
| V23 | 0.01361835 | See the paired report |
| P3 Run 1 | 0.01359954 | 0.03323569 |
| V23 with fixed −1 K | 0.01262660 | 0.03179152 |
| P4 Run 1, guarded −2 K | 0.01217930 | 0.03179793 |

Run 1 improved on P3 by **10.44%** on Building 5 (five wins) and **4.33%** on Building 8 (four wins). The simpler fixed −1 K policy essentially tied it on Building 8. The training difference between guarded and unguarded −2 K was small, so these results do not isolate the guard’s effect.

[Run 1 settings](results/run1/best.json) · [Training history](results/run1/history.json) · [Validation report](results/run1/evaluation_validation_864steps.json) · [Test report](results/run1/evaluation_test_864steps.json)

## Negative probes before Run 2

A train-only refinement picked −6 K, but validation loss regressed to **0.01271673**; the stronger cooling did not transfer to Phoenix or Singapore. The following follow-up probes used Building 5 as a development set, not independent evidence. They kept the heating guard and were not promoted or tested on Building 8.

| Probe | Building 5 loss |
|---|---:|
| Guarded −3 K | 0.01229932 |
| Guarded −4 K | 0.01203067 |
| Guarded −2 K plus up to 150 Pa pressure reduction | 0.01266353 |
| Guarded −3 K plus up to 200 Pa pressure reduction | 0.01253680 |

These pressure probes only reduced pressure on running air handlers when no served damper was more than 65% open; they respected V23’s minimum. The later flow-preserving pressure reset in `ahu.py` is a separate experimental option. Neither kind of pressure reset is used by Run 2.

[Per-scenario probe records](results/run1/development_probes.json)

## Run 1 reproduction and simulator version

Use the [README environment](README.md#reproduce-the-run-2-results). Install the [shared RL requirements](../common/requirements.txt) as well if rerunning P3 (it uses PyTorch). From the repository root:

```sh
python -m Co_Kaggle.g8.rl.p4.train --out p4_run1 --steps 864 --workers 4 --train-cache Co_Kaggle/g8/rl/p4/fixtures/pilot_train_864.json
python -m Co_Kaggle.g8.rl.p3.train --checkpoint Co_Kaggle/g8/rl/p3/results/run1/best.pt --out p3_val --split validation --steps 864 --workers 1
python -m Co_Kaggle.g8.rl.p4.train --checkpoint p4_run1/best.json --out p4_run1_val --split validation --steps 864 --workers 4 --p3-evaluation p3_val/evaluation_validation_864steps.json
```

Omit the cache for the full 20-case Run 1 training screen. For the three-day Building 8 comparison, use `--split test` on both evaluation commands and pass the matching P3 test report. Use a fresh output directory each time. The earlier Run 1 entry point also supports `--full` to evaluate to simulator termination; the published comparisons are three days.

Run 2 reports pair P3 and P4 Run 1 rows using the same scenarios and seeds. The vendored simulator and scenario tree is `dfa50efee6c8b5b93bb16e7d1f293e713d5b6f2b`. The [upstream airflow-weighted return-air correction](https://github.com/smart-buildings-2026/starter-kit/pull/3) is absent from that tree. Run 2 was not measured against the correction, on full episodes, or on Kaggle.
