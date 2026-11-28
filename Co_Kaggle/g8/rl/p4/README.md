# P4: V23 with earlier, colder cooling

P4 is a **hand-written HVAC controller tuned in the simulator**, not a trained reinforcement learning model. P3 uses Double DQN to choose among V23 planning profiles. P4 keeps V23 as the planner and applies one fixed set of rules to the current readings every five minutes. There are no learned weights and no runtime policy selector.

## Results

Each row averages five cases of 864 five-minute steps (three simulated days). Lower is better. Every controller in a row uses the same scenarios and seeds.

| Split | P3 Run 1 | P4 Run 1 | P4 Run 2 | Run 2 vs. P3 |
|---|---:|---:|---:|---:|
| Building 5, used to select Run 2 | 0.01359954 | 0.01217930 | **0.01125275** | **17.26% lower**, 4 of 5 wins |
| Building 8, tested after selection | 0.03323569 | 0.03179793 | **0.03008074** | **9.49% lower**, 3 of 5 wins |

Run 2 met the **15% validation goal** (loss at most 0.01155961). It did not reach the stretch goal below 0.010 or a 15% reduction on Building 8. Less discomfort outweighed higher energy and carbon loss. Phoenix got worse on Building 5; Atlanta and Fairbanks got worse on Building 8.

## What runs every five minutes

1. **Before planning:** When comfort mode is active or about to start (or the fallback schedule marks the step as occupied), V23 can plan against an internal cooling target **up to 0.45 K below** the normal cooling setpoint. This lets it start cooling earlier. It does not change the simulator thermostat, observations, or reward.
2. **After planning:** For each running air handler, lower V23’s supply-air temperature command by **2 to 4 K**, within the original command bounds. A zone calling for more cooling can move the reduction toward 4 K in mild outdoor conditions. If the outdoor reading is unusable, use 2 K before clipping.
3. **Heating guard:** Skip the supply-air reduction for that air handler if a served zone is more than **0.5 K below** its heating setpoint or required zone readings are missing. The guard is on the supply-air change, not on all V23 actions.

V23 still computes the equipment commands. Only the supply-air command is overridden after planning; the earlier cooling target can affect what V23 itself plans. **Fan-pressure reset is not in the selected configuration.**

## How Run 2 was selected

A fixed 1 K supply-air reduction improved Building 5 loss from **0.01362** (plain V23) to **0.01263**. That motivated testing earlier cooling and larger, bounded supply-air reductions.

1. **Screen:** Run five configurations on the same five cases spanning four training buildings (1, 2, 4, 7) and five weather locations. Keep the two lowest mean losses plus the best candidate by relative loss versus V23, removing duplicates. Two finalists remained.
2. **Choose:** Run both finalists on Building 5. The **0.85 K** margin was slightly better in the training screen, but its validation loss was **0.01536** versus **0.01125** for the **0.45 K** margin. Pick 0.45 K.
3. **Test:** Freeze the winning settings, then evaluate on Building 8. Building 8 was not used to choose them.

Both evaluation buildings use public weather traces for Atlanta, Denver, Fairbanks, Phoenix, and Singapore. The traces differ by building, but the weather locations are not unseen. This was not a full-episode or Kaggle evaluation. The checked-in simulator does not include the [upstream return-air correction](https://github.com/smart-buildings-2026/starter-kit/pull/3).

## Reproduce the Run 2 results

Run from the repository root in Python 3.12. Use a new output directory for each command. P4 code uses only this package
and `rl/common`, plus the shipped V23 notebook and simulator assets. It does
not need P0–P3 code or PyTorch to reproduce the published result. The install
command reuses the repository’s existing pinned simulator dependency list.

```sh
python -m pip install -r Co_Kaggle/g8/rl/p0/requirements-simulator.txt
python -m unittest Co_Kaggle.g8.rl.p4.test_ahu Co_Kaggle.g8.rl.p4.test_p4 -v

python -m Co_Kaggle.g8.rl.p4.train_ahu --checkpoint Co_Kaggle/g8/rl/p4/results/run2_ahu/best.json --out p4_val --split validation --workers 4
python -m Co_Kaggle.g8.rl.p4.train_ahu --checkpoint Co_Kaggle/g8/rl/p4/results/run2_ahu/best.json --out p4_test --split test --workers 4
```

To repeat the **selection** instead, first run the screen and then select on Building 5. Use `p4_selected/best.json` for the frozen evaluation above. The `p4_screen/best.json` file is only the training-screen winner, not the final controller.

```sh
python -m Co_Kaggle.g8.rl.p4.train_ahu --family sat --out p4_screen --workers 4
python -m Co_Kaggle.g8.rl.p4.train_ahu --select-from p4_screen/history.json --out p4_selected --workers 4
```

## Where to look in the diff

| File | What to read it for |
|---|---|
| [`ahu.py`](ahu.py) | Run 2 control rules. Start with `AdaptiveSAT`; `FlowReset` is an experiment. |
| [`train_ahu.py`](train_ahu.py) | Run 2 scenario screen, shortlist, and frozen evaluation. Despite the filename, it does not train an RL model. |
| [`train.py`](train.py) and [`model.py`](model.py) | Earlier Run 1 search and fixed offsets. Run 2 reuses the simulator rollout loop in `train.py`. |
| [`results/run2_ahu/`](results/run2_ahu/) | Frozen settings, selection history, and per-scenario validation/test reports. |

Some shared JSON fields use names such as `rl_loss`. For P4 these fields report the **rule-based controller’s loss**, not the output of a learned model.

[Earlier Run 1, negative probes, and simulator provenance](EXPERIMENTS.md)
