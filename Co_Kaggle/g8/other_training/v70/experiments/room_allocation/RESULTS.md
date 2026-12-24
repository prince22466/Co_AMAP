# Cross-checked V70 room-action development receipts

All changes relative to pristine V68 over 576 common-seed scored steps. Negative = less/better for numeric losses. Only actual temperature and energy meters, no model rewards.

| Case | Arm | Loss | Δ loss | Δ discomfort | Δ energy cost | Δ carbon | Δ electricity | Δ gas | Occupied cold/hot steps before → after | Worst miss before → after (K) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| m1_phoenix | oracle target widening (not deployable) | 0.00921418 | -3.225% | -2.933% | -3.267% | -3.081% | -24.203 kWh | +0.000 kWh | 0/52 → 0/54 | 0.540 → 0.538 |
| m1_phoenix | learned target widening | 0.00946055 | -0.638% | +0.050% | -0.658% | -0.622% | -4.909 kWh | +0.000 kWh | 0/52 → 0/53 | 0.540 → 0.539 |
| m1_phoenix | learned room-only coast | 0.00952129 | +0.000% | +0.000% | +0.000% | +0.000% | +0.000 kWh | +0.000 kWh | 0/52 → 0/52 | 0.540 → 0.540 |
| m4_fairbanks | oracle target widening (not deployable) | 0.04608710 | +9.551% | +496.900% | -3.306% | -4.004% | +0.034 kWh | -430.467 kWh | 148/0 → 367/0 | 3.090 → 4.357 |
| m4_fairbanks | learned target widening | 0.04186391 | -0.488% | +16.091% | -0.866% | -0.971% | -0.643 kWh | -103.264 kWh | 148/0 → 187/0 | 3.090 → 3.090 |
| m4_fairbanks | learned room-only coast | 0.04206900 | +0.000% | +0.000% | +0.000% | +0.000% | +0.000 kWh | +0.000 kWh | 148/0 → 148/0 | 3.090 → 3.090 |
| m4_fairbanks | room-only reheat trim | 0.04206900 | +0.000% | +0.000% | +0.000% | +0.000% | +0.000 kWh | +0.000 kWh | 148/0 → 148/0 | 3.090 → 3.090 |

Acceptance requires full 8,640-step paired horizons against both V67 and V68 on the separately locked panel; these results only screen options.
