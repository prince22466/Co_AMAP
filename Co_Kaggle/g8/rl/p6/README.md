# P6 · Train a comfort response policy against P5

P6 learns twelve weights for P5's cooling-margin and supply-temperature heads and a gain controlling how aggressively the planner corrects a zone's temperature error during comfort and pre-occupancy. Inference uses gateway observations and building metadata. The standalone Version 36 notebook embeds the frozen checkpoint.

## Paired simulator results

The comparator is the P5 pilot deployed in Version 35 (recorded public score 0.02945). The promotion target is a 15% reduction in the equally weighted mean scenario loss. The final fit and gain selection used training buildings 1, 2, 4 and 7. Building 5 also served as a development benchmark. Building 8 evaluated the frozen checkpoint.

| Split and horizon | P5 pilot | P6 | Reduction | Weather traces improved |
| --- | ---: | ---: | ---: | ---: |
| Building 5 validation, 864 steps | 0.01103825 | 0.00830926 | 24.72% | 3/5 |
| Building 8 test, 864 steps | 0.03071963 | 0.02467384 | 19.68% | 5/5 |
| Building 8 test, full episode | 0.03584176 | 0.02976511 | 16.95% | 5/5 |

Building 5 gained most in Singapore and Atlanta. Denver and Phoenix regressed by 0.50% and 0.52%. On the 864-step Building 8 replay, mean comfort, energy and carbon loss all fell. Dropping each weather trace in turn leaves an improvement of 15.90–26.37%. The full replay ran each scenario to termination. The vendored simulator returned 8,641 transitions for the configured 8,640-step episode. Full-episode reductions ranged from 5.56% in Fairbanks to 42.99% in Singapore. These comparisons use two public buildings and the repository's vendored physics. Hidden buildings and weather can change the ranking.

[Training returns](run1/training.json) · [Frozen checkpoint](run1/best.json) · [Validation pairs](run1/validation_864.json) · [Three-day test pairs](run1/test_864.json) · [Full-episode test pairs](run1/test_full.json)

## Training

1. Reuse 480 logged training episodes from P5 Run 1. For each of 60 perturbation directions, compute the positive-minus-negative loss difference on each of four paired building/weather cases. Normalize each difference by its paired mean with a 0.01 floor. Fit a regularized linear model of the directional derivatives, then take a bounded downhill step from the deployed P5 pilot. The training code checks every input scenario against the building-disjoint training split. Historical perturbations were sampled around different weights, so the fitted gradient is approximate.
2. With the new heads fixed, directly evaluate four zone-response gains. Each gain receives the same five 432-step simulator episodes across four training buildings and five climates. The gain 0.38 minimized mean loss at 0.0117883. In an initial pilot-weight screen, gains of 1 and 2 increased training loss relative to the original 0.52, motivating the smaller search range. With only the new heads and the original gain, an exploratory Building 5 replay scored 0.01212788.
3. Replay the frozen winner and the original P5 pilot with identical seeds on each evaluation case. The P5 Building 5 score reproduces the archived pilot. Each JSON report includes component losses, paired rows, the 15% cutoff and the count of improved traces.

## Reproduce

Run these commands from the repository root with Python 3.12. Choose a new output directory for each training run so its checkpoint and evaluation reports stay together.

```sh
python -m pip install -r Co_Kaggle/g8/rl/p0/requirements-simulator.txt
python -m Co_Kaggle.g8.rl.p6.train train --out p6_run
python -m Co_Kaggle.g8.rl.p6.train validation --out p6_run
python -m Co_Kaggle.g8.rl.p6.train test --out p6_run
python -m Co_Kaggle.g8.rl.p6.train test --out p6_run --full
python -m Co_Kaggle.g8.rl.p6.export p6_run/best.json p6.ipynb
python -m Co_Kaggle.g8.rl.p6.check_export p6_run/best.json p6.ipynb
python -m unittest Co_Kaggle.g8.rl.p6.test_p6
```

The export check compares both action arrays, including their dtypes, on every step of a 432-step training trace. The released notebook matched on all 432 steps, including 154 steps where its commands differed from V23. The organizer’s local gRPC gateway also executed the standalone notebook on the public Atlanta scenario for 432 steps. Its submission file recorded mean reward −0.001744409, matching the corresponding simulator loss to within 0.000000001.
