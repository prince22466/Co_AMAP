# Combined V74 development ablation

Exact parent: merged V73 notebook SHA-256 `fad90ee364ac35ef9a73a31cf62d03eea8a44a9da67902b1cb5e83ee34640ae2`. Four known development FIT scenarios, 2,592 actual decisions per arm (10,368). Nothing here is an independent, final or hosted benchmark.

The marginal-service experiment evaluates native executed dispatch against signed target proposals; because no candidate passed its strict predicted service/resource gate on any of the four cases, it in effect removes V73's positive readiness target tightening. It matches every V72 action on the four scenarios. The physical vacancy guard screens native individual-room vacancy service relaxation using present, pending, and next unforced model forecasts with uncertainty and contiguous evidence; it does not change the occupancy estimator.

The combined arm is a separate ablation that appends the physical guard to the frozen initial service candidate (not the subsequently instrumented or expanded service search). No new marginal service candidate was selected in the combined arm (10,033 distinct alternatives); changes are attributable to vacancy admission and removal of blind readiness tightening. The combined result does **not** show both mechanisms optimizing independently; it tests their interaction.

| Arm | Mean total loss | Loss change vs V73 | Energy | Carbon | Discomfort | Strict cases |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V73 | 0.01152931336 | — | — | — | — | — |
| Physical coast | 0.01149248167 | −0.31946% | +0.10735% | +0.05019% | −2.24729% | 0/4 |
| Learned + physical | 0.01149253181 | −0.31903% | +0.10756% | +0.05033% | −2.24557% | 0/4 |
| Initial marginal only | 0.01152725579 | −0.01785% | −0.08531% | −0.09116% | +0.32960% | 0/4 |
| Combined | 0.01149020273 | −0.33923% | −0.00165% | −0.05169% | −1.85016% | 0/4 |

All aggregate metrics improve versus V73 for the combined arm, but its approximately 0.00165% energy reduction is not material, the per-case strict gate fails (89 tail-metric failures), and compared with V72 its energy and carbon increase by 0.08374% and 0.03951%. There were 2,994 changed actions vs V73 and no new >2 K occupied excursions. Worst paired deterioration vs V73 is 0.10086 K; vs V72 is 0.06601 K. No promotion; no new canonical notebook. Full aggregate comparisons retain all cases and both comparators.

## Reproduction

The initial service suffix is archived exactly, including its modified rollout scorer. From exact V73 reproduce using:

```sh
python rebuild_frozen_service.py "submission-nb - Version 73.ipynb" service.ipynb
python build_combined.py --service service.ipynb --service-sha b7a8abbd289175e4b3a6baf065b2a03c0e427a03a2b29416bb61b6b58ba0a56c \
  --vacancy-overlay ../vacancy_service/vacancy_overlay.py --vacancy-sha 59ad6f10dcf60ac71864858fbbf616a9ce3814eddf71f5910a9b8b07d41485c6 --out joint.ipynb
```

See `joint.build.json` for exactly rebuilt notebook SHA. The benchmark reuses the previous V73 helper modules, two protocol files and historical FIT index; copy `v73_eval.py`, `v73_metrics.py`, `v73_model.py`, `tail_detail.py`, `protocol.json`, `soft_protocol.json` from the exact V73 research directory. Run benchmark.py with --notebook, --pin, --repo, --fit-index, --v71, --v72, --arm v74, --case, --out. Each case must run independently. Compare with existing V72 and reviewed V73 receipts using compare.py, not raw trace exports. A parity rerun using the exact reviewed V73 notebook reproduced all 2,592 prior tr-count01 source pins, action/observation, reward metrics, meters, and emitted-history and storage checks. Only aggregate outputs are published.
