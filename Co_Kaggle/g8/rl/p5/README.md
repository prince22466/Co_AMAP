# P5 · Learning when to adjust cooling

P5 trains a continuous residual policy on simulator returns. It starts at P4 Run 2 and learns how much earlier V23 should plan for cooling and how much colder each active air handler should run. Zero weights reproduce the P4 commands. A learned policy must beat that starting point on Building 5 to replace it as the best checkpoint.

## Train on CPU

From the repository root, with your Python 3.12 simulator environment active, run the following. An existing P3/P4 environment can use the training command directly.

```powershell
python -m pip install -r Co_Kaggle/g8/rl/p0/requirements-simulator.txt
python -m Co_Kaggle.g8.rl.p5.train --out Co_Kaggle/g8/rl/p5/results/run1 --workers 4
```

The default run performs 10 updates. Each evaluates three pairs of perturbed policies on four training cases for 864 five-minute steps per case. This uses **207,360 training steps** plus **up to 25,920 validation steps** (the initialization and five candidate evaluations). The workers parallelize independent simulator episodes. The actor and optimizer use NumPy and run on CPU.

Each completed update saves optimizer progress to `history.json` and the validation winner to `best.json`. To resume after interruption, repeat the training command with `--resume`. To extend the run, add `--updates 20` for 20 total updates. Keep the data path, seed, horizons, optimizer settings and validation interval the same. An interrupted update repeats with the same scenarios, seeds and perturbations.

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
4. Every two updates and at the final update, the unperturbed actor runs on all five Building 5 scenarios. If the weights exactly match the saved winner, the trainer reuses its same-seed validation rows. A strictly lower mean loss promotes the candidate. A selected `update: 0` means training has yet to improve on P4. The optimizer continues from its latest weights even when validation retains an older policy. Building 8 runs only through explicit frozen evaluation.

## Score the frozen winner

```powershell
python -m Co_Kaggle.g8.rl.p5.train --checkpoint Co_Kaggle/g8/rl/p5/results/run1/best.json --out p5_val --split validation --workers 4
python -m Co_Kaggle.g8.rl.p5.train --checkpoint Co_Kaggle/g8/rl/p5/results/run1/best.json --out p5_test --split test --workers 4
```

Both commands replay the winner and P4 with the same seeds. At the standard 864-step horizon the evaluator verifies the live P4 component losses against the archived per-case P4 results before comparing to the paired P3 Run 1 records from that archive. The evaluation JSON includes individual scenarios, score differences versus P4, fractional reduction versus P3, the 15% threshold, and whether the score is below 0.01. Shorter checks report only the live P4 comparison.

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

The short command exercises collection, optimization, selection and persistence. A Sunday-only rollout can give identical returns for both perturbations. In that case the trainer correctly records a zero weight step. Check the console’s `signal_pairs` (pairs with an absolute loss difference above 1e-12) and `weight_step` to distinguish an uninformative batch from a learned policy that failed validation. The 16-step validation is only an execution check.
