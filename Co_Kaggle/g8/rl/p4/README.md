# P4: Episodic policy search over a supply-air residual

P3's seven profiles adjust internal V23 planning weights. Its Run 1
checkpoint improved the original V23 validation score from 0.0136183537 to
0.0135995366. P4 instead gives the learner direct, bounded control of the
supply-air temperature (SAT) of air handlers V23 already turned on. It does
not change fan, boiler, damper, water, recirculation, or on/off commands.

P4 is a finite-class, derivative-free policy search using simulator returns,
not PPO, DQN or imitation learning. The full search compares seven policies on the same 20 training scenarios
and seeds. The compact search compares four policies on five scenarios that
cover all four training buildings and all five climates. The family contains zero residual, fixed
SAT offsets of −0.5, −1, −1.5 and −2 K, and heat-guarded versions of −1 and
−2 K. For a guarded policy, a running AHU keeps its original command when
any decoded zone is more than 0.5 K below the heating setpoint or a decoded
zone temperature is missing. Actions are recomputed from current gateway
observations every five minutes and clipped to V23's original SAT bounds.
The maximal mean undiscounted training return selects the checkpoint.
A static policy can win; do not infer a benefit from state feedback without
comparing against the fixed −1 K control.

## Reproduction

Use Python 3.12 with the P0 simulator requirements and the shared RL
requirements (PyTorch is needed for P3, not P4). From the repository root:

```sh
python -m pip install -r Co_Kaggle/g8/rl/p0/requirements-simulator.txt
python -m pip install -r Co_Kaggle/g8/rl/common/requirements.txt
python -m unittest Co_Kaggle.g8.rl.p4.test_p4 Co_Kaggle.g8.rl.p3.test_p3 -v
python -m Co_Kaggle.g8.rl.p4.train --out p4_run --steps 864 --workers 4 --train-cache Co_Kaggle/g8/rl/p4/fixtures/pilot_train_864.json
python -m Co_Kaggle.g8.rl.p3.train --checkpoint Co_Kaggle/g8/rl/p3/results/run1/best.pt --out p3_eval --split validation --steps 864 --workers 1
python -m Co_Kaggle.g8.rl.p4.train --checkpoint p4_run/best.json --out p4_eval --split validation --steps 864 --workers 4 --p3-evaluation p3_eval/evaluation_validation_864steps.json
```

The compact command reuses the original V23 and −1 K rollouts from the prior
residual pilot. The fixture contains their first 864 steps, all from training
buildings. The two −2 K variants are run fresh against the same scenarios and
seeds. Omit `--train-cache` for the separate full 20-scenario search.

Repeat the last two commands with `--split test` and
`--p3-evaluation p3_eval/evaluation_test_864steps.json` for the held-out
building. The simulator processes are independent; lower worker counts if
memory is limited. Use new output paths when repeating the same split.
`--full` with a checkpoint evaluates to actual simulator termination.
Training, validation and test use the same building split as P3. The
matched P3 comparison uses 864 simulator steps (three days), not full
episodes and not the Kaggle leaderboard. Building 8 does not influence
checkpoint selection.

## Run 1

The compact search selected −2 K with a 0.5 K heating-error guard on train
only. The matched local validation results were:

| Building 5 (5 cases, 864 steps each) | Mean loss |
|---|---:|
| V23 | 0.01361835 |
| P3 Run 1 | 0.01359954 |
| V23 with fixed −1 K | 0.01262660 |
| P4 Run 1 | **0.01217930** |

P4 improved on P3 in all five scenarios, with **10.44% lower mean loss**.
The fresh V23 rollout matched the archived P3 baseline scenario by scenario.
The training difference between guarded and fixed −2 K was small; this
comparison does not establish that the heat guard itself is responsible for
the validation gain.

See [checkpoint](results/run1/best.json),
[training history](results/run1/history.json), and
[paired validation](results/run1/evaluation_validation_864steps.json).

The frozen checkpoint was also evaluated on five Building 8 scenarios
(864 steps each). P4 scored **0.03179793**, versus **0.03323569** from
rerunning the saved P3 checkpoint, for a **4.33%** improvement and wins
in four of five cases. The fixed −1 K control scored 0.03179152, effectively
tied with P4 on that building. See the
[held-out report](results/run1/evaluation_test_864steps.json).

## Acceptance gate and follow-up probes

The hard gate is a 15% reduction from P3 on the same 864-step validation,
or loss at most **0.0115596061**. Below 0.010 is the stretch target. Run 1
did not clear the hard gate.

A separate train-only refinement chose −6 K with the same heat guard,
but validation regressed to 0.01271673: stronger cooling did not transfer
to Phoenix or Singapore. A subsequent development sweep gave:

| Validation-only probe | Mean loss |
|---|---:|
| −3 K | 0.01229932 |
| −4 K | 0.01203067 |
| −2 K and fan-pressure reduction up to 150 Pa | 0.01266353 |
| −3 K and fan-pressure reduction up to 200 Pa | 0.01253680 |

All probes retained the 0.5 K heat guard. The pressure probe was limited
to running AHUs with no VAV damper more than 65% open and did not reduce
pressure below the V23 minimum. The −4 K probe was best numerically
(11.54% below P3), but was checked on validation as a development probe,
not as an independent result. None met 15%; none was promoted or tested
on Building 8. The original Run 1 checkpoint remains unchanged.
[Per-scenario probe records](results/run1/development_probes.json)
