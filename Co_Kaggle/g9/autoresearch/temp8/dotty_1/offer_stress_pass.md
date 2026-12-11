# Temp 8: plan for a lost offer, not just the headline projection

These are hypothetical local scores from integer frames. No seed below exists. When a single target reverts, use S13's next available baseline (which is a grid only for intentional omissions); if an entire seed is removed, recompute using other seeds' remaining offers. Do not count maximum per-size gains twice.

| Hypothesis | Local projection | Worst single loss, size | Local after loss |
|---|---:|---:|---:|
| 318 at 17.9847 | 22.03975731 | 309 | 22.04062769 |
| 75 at 8.9620 | 22.03993244 | 72 | 22.04441078 |
| 58, 75 and 94 each 0.02 below grid | 22.03826036 | 56 | 22.04093297 |

A more useful test box is 17.9844 for 318 (worst one-target loss still 22.03982174). Side 8.9573 for 75 projects 22.03999017 after the worst loss; that margin is too thin to treat as a release guarantee. Losing the entire seed on either solo route returns to S13.

Once offers exist, rerun with exact verified per-size results and provenance, and add a separate grid-only parser-failure stress wherever the next valid baseline might not be used. Keep the report separate from the Kaggle receipt.
