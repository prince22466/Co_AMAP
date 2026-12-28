# experiment_1: original Astra 6.2 Ultra vs V76

One continuing Singapore 7 public scenario, seed 184271, five authorized partial-run segments, not five independent scenarios. Astra 6.2 (gpt-6.2-astra), reasoning effort Ultra, controlled each step directly with the original [environment](../environment/README.md) and [tool_suit_1](../tool_suit_1/README.md) only. No actual loss, future readings, hidden room occupancy, or V76 output was exposed to Astra.

| Segment | New committed steps (inclusive) | New commands | Total |
|---|---:|---:|---:|
| [pilot_1](pilot_1/README.md) | 0-388 | 389 | 389 |
| [pilot_2](pilot_2/README.md) | 389-796 | 408 | 797 |
| [pilot_3](pilot_3/README.md) | 797-1219 | 423 | 1,220 |
| [pilot_4](pilot_4/README.md) | 1220-2492 | 1,273 | 2,493 |
| [pilot_5](pilot_5/README.md) | 2493-4108 | 1,616 | 4,109 |

Each pilot retains the original published command records, comparison aggregates and relevant receipts. All five pilot subdirectories were moved from results/ without altering any bytes. See the [final matched 4,109-step comparison](pilot_5/comparison.json) and [pilot 5 summary](pilot_5/README.md). The action layout is in [pilot 1's action schema](pilot_1/action_schema.json). Daily and phase tables remain in the corresponding pilot directories. This is 47.56% of the 8,640-step scenario; no full-episode or competition performance claim.

The matched partial-prefix mean loss was 0.005845753 for Astra and 0.005553594 for V76, +5.26%; Astra's aggregate discomfort was 88.35% lower, but energy cost and carbon were respectively 8.42% and 8.06% higher. This is a descriptive same-seed comparison with different closed-loop state histories, not proof of causal superiority of an action.

[tool_suit_2](../tool_suit_2/README.md) was developed after experiment_1. It is not part of this recorded run. Its prediction audits are offline public-observation research only. A prospective run requires a separately recorded experiment identity, suite version, model/effort and authorized runtime.
