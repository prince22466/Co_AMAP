# P5 · Learning when to adjust cooling

P5 trains a continuous residual policy on simulator returns. It starts at P4 Run 2 and learns how much earlier V23 should plan for cooling and how much colder each active air handler should run. Zero weights reproduce the P4 commands. A learned policy must beat that starting point on Building 5 to replace it as the best checkpoint.

## Measured pilot

One train-only update, using a single perturbation pair on four training cases for 432 steps each, produced a nonzero actor. All 30 traces start Sunday at 06:00. This training window includes Monday occupancy. Building 5 selected the resulting weights after a standard 864-step replay on each of its five cases.

| Building 5 mean loss | Score | Reduction vs. P3 |
|---|---:|---:|
| P3 Run 1 | 0.01359954 | — |
| P4 Run 2 / zero-weight P5 | 0.01125275 | 17.26% |
| **Trained P5 pilot** | **0.01103825** | **18.83%** |

The trained actor lowered P4 loss by **1.91%**. Atlanta contributed the largest improvement, while Singapore regressed. The pilot cleared the 15% target and remained above 0.01. Building 5 is the selection set. Building 8 was reserved for evaluation after the full run. The [frozen pilot checkpoint](results/pilot/best.json) and [per-case training and validation evidence](results/pilot/pilot.json) are included.

## Train on CPU

From the repository root, with your Python 3.12 simulator environment active, run the following. An existing P3/P4 environment can use the training command directly.

```powershell
python -m pip install -r Co_Kaggle/g8/rl/p0/requirements-simulator.txt
python -m Co_Kaggle.g8.rl.p5.train --init-checkpoint Co_Kaggle/g8/rl/p5/results/pilot/best.json --out Co_Kaggle/g8/rl/p5/results/run1 --workers 4
```

This command replays both P4 and the supplied pilot at startup and starts from the lower validation loss. Omit `--init-checkpoint` to learn from P4 directly. The default run performs 10 updates. Each evaluates three pairs of perturbed policies on four training cases for 864 five-minute steps per case. This uses **207,360 training steps** plus **up to 25,920 validation steps** (the P4 initialization and five candidate evaluations), plus 4,320 steps when evaluating a supplied initial checkpoint. The workers parallelize independent simulator episodes. The actor and optimizer use NumPy and run on CPU.

Each completed update saves optimizer progress to `history.json` and the validation winner to `best.json`. To resume after interruption, replace `--init-checkpoint PATH` with `--resume` in the training command. To extend the run, add `--updates 20` for 20 total updates. Keep the data path, seed, horizons, optimizer settings and validation interval the same. An interrupted update repeats with the same scenarios, seeds and perturbations. If initialization stopped before the first history was saved, repeat the original command. A second writer targeting the same run or evaluation report exits before it can overwrite the first.

## What the model learns

At each five-minute step, the actor reads outdoor temperature, the worst heating and cooling errors across valid zones, and whether comfort mode is active or approaching. A bias and these five features feed two bounded linear heads with tanh outputs. Twelve weights control two physical quantities.

| Output | Zero weights | Range after training |
|---|---:|---:|
| Margin below the normal cooling target when V23 plans | 0.45 K | 0–0.90 K |
| Shift added to both ends of P4’s per-air-handler 2–4 K supply reduction | 0 K | −2 to +2 K |

The existing P4 controller still computes the offset separately for each running air handler from its local cooling demand and outdoor conditions. Its missing-reading checks, heating guard and command bounds also apply to P5. The shared actor can react differently on a hot occupied afternoon and a cool morning without learning a separate table for every building. Inference uses current gateway signals.

## How training gets feedback

1. Each update draws orthogonal directions in weight space. For each direction it runs a positive and a negative perturbation with **identical building, weather, horizon and random seed**. The perturbation stays fixed within the rollout, allowing delayed comfort and energy effects to enter its return.
2. The optimizer subtracts paired mean losses within each case, averages across buildings, and moves the actor toward lower loss. The objective is the simulator’s negative reward per step, using its original comfort, energy and carbon weights. The trainer logs all three components for each perturbation and scenario. A cap on update length limits the effect of a large return difference.
3. A batch contains one weather trace per training building (1, 2, 4 and 7). All 20 building/weather pairs appear exactly once every five updates. Rollouts start at the scenario reset, so `--train-steps` controls how much of each trace contributes. Only training cases enter gradient estimates.
4. Every two updates and at the final update, the unperturbed actor runs on all five Building 5 scenarios. If the weights exactly match the saved winner, the trainer reuses its same-seed validation rows. A strictly lower mean loss promotes the candidate. A selected `update: 0` means the new run retained its initial winner. The checkpoint’s `origin` distinguishes P4, a supplied checkpoint, and training in this run. The optimizer continues from its latest weights even when validation retains an older policy. Building 8 runs only through explicit frozen evaluation.

## Score the frozen winner

```powershell
python -m Co_Kaggle.g8.rl.p5.train --checkpoint Co_Kaggle/g8/rl/p5/results/run1/best.json --out p5_val --split validation --workers 4
python -m Co_Kaggle.g8.rl.p5.train --checkpoint Co_Kaggle/g8/rl/p5/results/run1/best.json --out p5_test --split test --workers 4
```

Both commands replay the winner and P4 with the same seeds. At the standard 864-step horizon the evaluator verifies the live P4 total and component losses against the archived per-case P4 results before comparing to the paired P3 Run 1 records from that archive. The evaluation JSON includes individual scenarios, score differences versus P4, fractional reduction versus P3, the 15% threshold, and whether the score is below 0.01. Shorter checks report only the live P4 comparison.

| Local benchmark (five traces each, lower is better) | P3 Run 1 | 15% target | P4 Run 2 reference |
|---|---:|---:|---:|
| Building 5, checkpoint selection | 0.01359954 | ≤0.01155961 | 0.01125275 |
| Building 8, frozen evaluation | 0.03323569 | ≤0.02825033 | 0.03008074 |

Read `history.json → best_evaluation` for the selected policy, or `updates[-1].validation` for the latest candidate if it was evaluated. A lower `perturbation_mean` in the console can reflect that update’s weather mix. Use the fixed validation or frozen test reports to compare policies. All quoted benchmarks use the shipped simulator and three-day traces.

## Developer checks

```powershell
python -m unittest Co_Kaggle.g8.rl.p5.test_p5 -v
python -m Co_Kaggle.g8.rl.p5.train --out p5_smoke --updates 1 --directions 1 --train-steps 120 --eval-steps 16 --workers 2
```

To reproduce the measured pilot from P4, run `python -m Co_Kaggle.g8.rl.p5.train --out p5_pilot --updates 1 --directions 1 --train-steps 432 --workers 4`. Default validation uses the standard 864 steps.

The short command exercises collection, optimization, selection and persistence. A Sunday-only rollout can give identical returns for both perturbations. In that case the trainer correctly records a zero weight step. Check the console’s `signal_pairs` (pairs with an absolute loss difference above 1e-12) and `weight_step` to distinguish an uninformative batch from a learned policy that failed validation. The 16-step validation is only an execution check.
