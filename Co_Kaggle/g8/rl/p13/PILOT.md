# P13 pilot: a cleaner control strategy, but no advantage over P10

The paired short-run experiment used Fairbanks (building 7), Denver
(building 8), and Phoenix (building 4). Each controller started fresh for
864 scored steps; occupancy seed 184271 and convection seed 184272 were
explicitly set. Exact notebook-to-actor parity passed for all 27 runs.
These are known layouts with a different RNG realization, not the
full evaluation or the Kaggle holdout.

| Plant/meter mode | P10 | P11 | P13 | P13 change vs P10 |
| --- | ---: | ---: | ---: | ---: |
| Stock | 0.00425724 | 0.00345225 | 0.00425764 | +0.009% |
| Instantaneous boiler | 0.00372605 | 0.00541166 | 0.00372645 | +0.011% |
| Meter uses measured supply | 0.00425623 | 0.00439526 | 0.00425663 | +0.009% |

P13 was essentially tied with P10, not an improvement. The stock
conclusion does not change just because P11's advantage disappears in
a stress mode. V40 remains the accepted baseline. There is no Kaggle
submission, and the draft should not be promoted on this evidence.

See [the exact paired results](results/pilot.json), including comfort,
energy, carbon, and the confirmed gateway checks.

## Fairbanks stock ablation

| P10 | Duty only | Heat feedback only | Both |
| ---: | ---: | ---: | ---: |
| 0.005289982 | 0.005291019 | 0.005289982 | 0.005291019 |

[Exact ablation receipt](results/ablation.json). One scenario does not establish the impact of an individual mechanism elsewhere.
