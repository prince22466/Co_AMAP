# Frozen occupancy veto × safe standby rejoin: exposed diagnostic, rejection

**Status: not a promoted controller, not an independent test and not a 10% win.** This is a predeclared, one-scenario follow-up to the already exposed Denver5 room-47 opening regression. It deliberately does not tune the occupancy model, its threshold, room-specific rules, energy/comfort weights, numerical tolerances or the standby-rejoin parent.

## Exact composition and lock

- Exact stock scenario `building_train_5/denver_3`, original start `2023-04-09T06:00:00` local, 1,160 five-minute steps, seed `701613`, unmodified original configuration. Every timestamp and per-room actual occupancy hash matches the earlier 1,160-tick V68 diagnostic. The prior rejoin full-run receipt independently establishes full-run occupancy/time identity with V68.
- Frozen safe standby-rejoin notebook SHA-256 `69eee3aa33b3dd4d8e6f08dd969985b120d6deae8614c63235abf5442d9ac7d1`.
- Prior frozen augmented-x learned occupancy weights SHA-256 `bb82cfd9956942d0692a2389875de63f988e31d766d3320730550ca08400dcaa`, selected family `x`, mode `veto`, native-intersection threshold `0.6419429805353583`. Prior model-freeze receipt SHA-256 `0a9649a7f23792e6efe8bbf537e9be2169a477187925a736586a9f36e5181e6a`. No test data, new fit, recalibration or post-hoc patch was used.
- Composition notebook SHA-256 **`e039a92ee91e8e152b9e8698809689fbe5f424efd2fdb4e8773bbecf2fb5d3a2`**. The controller-cell prefix matches rejoin exactly, and appended occupancy source plus compressed embedded model payload matches the prior learned+original retention notebook byte-for-byte (suffix SHA-256 `b6f882178f76887fa1326f1270d11e15bb06ab403e5f1f1277fd2bd37826e564`). Builder change only authorizes the exact rejoin parent hash. `composition-verification.json` and `static-mro-check.json` record equality checks and the inherited method-resolution order.
- `diagnostic-lock.json` SHA-256 `15a1f6ad11a8d06ddebf536193c7a4f79599cd1880f412b500304ef7a909b96b` and runner SHA-256 `488edb521e3b0773cb81d2d865e5061f3109ecb17ad2669d462bf96b45329a73` were fixed before actions. Evaluator uses original scorer and action validation, evaluator-only actual room labels, air/water output, inventory and occupancy hashes, without supplying any of them to the controller. No fresh holdout or protected evaluation case was accessed.
- First launch hit an evaluator-only relative output path `FileNotFoundError` while writing `mapping.json` after entering the simulator working directory, **before `env.reset`, a policy action, or a score**. The empty output directory was preserved and renamed. The authorized retry only changed command-line paths to absolute, kept notebook, runner, weights, threshold, seeds and data unchanged, and completed all 1,160 rows in 296.23 s after reset. `setup-retry.json` and `logs/` document this setup issue and exact log digests. One simulator worker ran at a time.

## Full prefix: 26,467 occupied room-steps

Weighted component means (lower is better). Raw kWh are modeled meter readings, separate from weighted energy cost. Exact values and all strict gates are in `comparison.json`.

| Arm | Loss | Weighted E | Weighted C | Weighted D | Cold | Hot | Worst cold K | Worst hot K | Gas kWh | Electric kWh |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V68 stock | .0028289513 | .0009894112 | .0017376202 | .0001019199 | 32 | 118 | .383759 | .525635 | 1547.391725 | 194.575224 |
| Original unsafe V70 | .0026723904 | .0009406365 | .0015898522 | .0001419016 | 13 | 149 | .244354 | .878998 | 1407.988751 | 194.468617 |
| Frozen learned veto + original V70 | .0025709319 | .0009493292 | .0015936717 | .0000279310 | 17 | 85 | .155884 | .500854 | 1409.823706 | 197.723588 |
| Safe rejoin alone (exact archived slice) | .0028111663 | .0009849189 | .0017243275 | .0001019199 | 32 | 118 | .383759 | .525635 | not archived | not archived |
| **Frozen learned veto + safe rejoin** | **.0027796732** | **.0009950409** | **.0017290767** | **.0000555556** | **36** | **86** | **.397827** | **.495026** | **1537.302543** | **198.336955** |

Combination versus V68: total loss -1.741921%, weighted energy **+0.568996%**, weighted carbon -0.491677%, weighted discomfort -45.490933%. Gas falls 10.089182 kWh while electricity rises 3.761731 kWh; fan electricity increases by 4.893785 kWh. Weighted energy cost is not identical to total raw kWh. More cold room-steps and a larger worst cold excursion independently fail strict comfort protection.

## Next opening, ticks 1151–1159: 192 occupied room-steps

| Arm | Loss | Weighted E | Weighted C | Weighted D | Cold | Hot | Worst cold K | Worst hot K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V68 | .0222563623 | .0049208948 | .0141271222 | .0032083452 | 14 | 9 | .377563 | .525635 |
| Original V70 | .0147482450 | .0036132761 | .0100136182 | .0011213507 | 4 | 9 | .147369 | .524933 |
| Learned + original V70 | .0148537444 | .0036583386 | .0101704805 | .0010249253 | 6 | 10 | .155884 | .426514 |
| Rejoin alone | .0222563623 | .0049208948 | .0141271222 | .0032083452 | 14 | 9 | .377563 | .525635 |
| **Learned + rejoin** | **.0224078913** | **.0049812891** | **.0143229907** | **.0031036115** | **15** | **10** | **.386322** | **.421143** |

The combined opening score worsens 0.680835% despite lower weighted discomfort. Weighted energy +1.227303%, carbon +1.386471%, discomfort -3.264416%. One extra cold and one extra hot room-step; strict opening comfort fails. The combination uses 104.192915 gas and 1.831820 electric modeled kWh during nine opening ticks. Earlier opening raw meters and CV/slab prefix inventory were not logged, and must not be reconstructed from unrelated full-episode totals. No tolerance or rounding change is used to suppress tail crossings.

### Exact room-47 event (AHU 5, tick 1159, UTC end `2023-04-13T06:45:00Z`)

Temperature and count are actual scored evaluator measurements, not controller features. One actual occupant in room 47 and upper comfort bound 297 K (lower 294 K). The old logs omitted exact room-47 occupancy, but the new log supplies it and the matching complete per-room occupancy hash and verified room bounds establish comparability.

| Arm | Scored room-47 temperature K | Hot excess K | All occupied hot rooms at tick |
|---|---:|---:|---:|
| V68 | 296.9992370605469 | 0 | 0 |
| Original V70 | 297.0013122558594 | .001312255859375 | 1 |
| Learned + original V70 | 297.0037536621094 | .003753662109375 | 1 |
| Rejoin alone | exact temperature not archived | 0 occupied excess | 0 |
| **Learned + rejoin** | **297.001708984375** | **.001708984375** | **1** |

The composite crossing is smaller than the earlier learned crossing, but is still 56 float32 ULP above 297 K and must count. Composite t1159 has actual damper `.22299566865`, actual flow `.1410348443 m³/s`, supply `290.081386568 K`, zero room reheat/water flow, and solver diagnostic delivered air cooling `−1178.233934 W`; actual and virtual tank are both exactly 350 K. The room was already occupied at t1158, previous scored temperature 296.974365 K. The last direct learned vacancy veto anywhere in the building occurred at tick1018, and there are no native vacancy proposals in ticks1149–1159. This is a delayed closed-loop effect, not a contemporaneous false-vacancy admission at the crossing. It is not proof that one isolated damper or thermal-memory coefficient uniquely caused the excursion.

At the historical room-70 hot event t1011, the new combined room is 296.95123291015625 K, vs 296.95855712890625 K for V68/rejoin and 297.8789978027344 K for unsafe V70. Thus the original major tank-mediated hot excursion remains repaired, but does not explain away the room-47 reopening failure.

## Actual rejoin safety audit, model activation, inventory

| Counter | Rejoin only | Rejoin + veto |
|---|---:|---:|
| Retention-command steps | 161 | 166 |
| No-flow rejoin deferrals | 3 | 3 |
| Denied retention steps | 77 | 77 |
| Active virtual-reference gap steps | 0 | 0 |
| Unverified-gap steps | 0 | 0 |
| Inverse-compensation steps | 0 | 0 |

Independent composite audit also confirms zero absolute actual/virtual water-temperature gap on all positive-flow supported steps. Max retained floor 317.4998152256012 K. The composite changes 383 action hashes compared with safe rejoin alone and 489 compared with learned+original V70. Native vacancy proposals 4,033 (125 falsely empty), applied vacancies 769 (24 falsely empty), vetoed 3,264 room actions (101 falsely empty and 3,163 true vacancy), 171 veto calls, all 1,160 model calls supported. The frozen model demonstrably activates but does not pass strict controller criteria.

Both measured initial inventories are identical: control volumes 0 kWh, slab 0 kWh, tank80.1166666667 kWh above294 K. Composite terminal control volumes−470.5226471144 kWh, slab167.4786133427 kWh and tank97.5333333333 kWh, tank350 K. These sensible inventories are physical-model quantities relative to294 K, not electricity or billing. The original arms' prefix terminal tank is also350 K; no exact earlier 1,160-step CV/slab snapshots exist. Rejoin's 8,640-tick receipt has full-episode meters and ending inventory, not prefix meters/end-state; `comparison.json` explicitly uses null for missing values. Rejoin-only room47 temperature was not stored, and its zero actual aggregate opening-hot count at tick1159 is the supported conclusion.

Eleven occupied rooms have at least one worsened opening per-room tail statistic versus stock V68 (computed only for measured detailed opening window using identical actual occupancy and validated comfort bounds). The entire per-room list is recorded, not averaged away.

## Interpretation and follow-up

This fixed factorial-style diagnostic gives compelling negative evidence: the revised parent eliminates unsafe positive-flow tank mismatch, yet a frozen occupancy veto carried over from prior fit cannot ensure unchanged opening comfort under closed-loop feedback. The learned overlay also costs additional electricity and weighted energy compared with the V68 controller. Neither classifier performance on native trajectories nor correcting one plant mechanism guarantees safe deployed action changes. New work should separately gather causal evidence under relevant training trajectories and enforce candidate-action/room-comfort safety through plausible future opening, with bounded uncertainty and honest abstention. Do not select or tune a room-specific threshold, scoring deadband, or model from this exposed Denver outcome. Fresh locked evaluations remain untouched. Rejoin alone remains the better proven repair for this particular regression.

## Reproduction (workspace paths omitted)

This additive archive contains the compiled exact composition, parent notebooks, frozen occupancy model/receipt and original comparator logs. Archive traces are the already exposed prefix or already exposed original full Denver replay; not any new evaluation panel. From the archive root set `REPO` to the pinned Co_AMAP checkout containing the competition data, use the previously prepared compatible simulator Python environment (`PYTHON`), and keep paths absolute to avoid the documented setup-only error.

```bash
ROOT=$(pwd)
# Exact original composition; verify sha256 matches documented build receipt.
"$PYTHON" "$ROOT/source/build_notebook.py" \
  "$ROOT/source/rejoin.ipynb" "$ROOT/source/frozen-model.json" \
  "$ROOT/rebuilt.ipynb" --mode veto --family x
sha256sum "$ROOT/rebuilt.ipynb" # e039a92e...

# Data-only audit of existing exact logs (does not launch a simulation).
"$PYTHON" "$ROOT/compare.py" \
  --native68 "$ROOT/baselines/native68" --orig70 "$ROOT/baselines/orig70" \
  --learned-orig70 "$ROOT/baselines/learned_orig70" --rejoin "$ROOT/baselines/rejoin" \
  --combined "$ROOT/denver-composed" --out "$ROOT/rebuilt-comparison.json"
cmp "$ROOT/rebuilt-comparison.json" "$ROOT/comparison.json"

# Optional reproduction of this exposed diagnostic only (one worker).
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
"$PYTHON" "$ROOT/replay_compose.py" --repo "$REPO" \
  --notebook "$ROOT/source/rejoin-aug-x-veto.ipynb" \
  --archive "$ROOT/baselines/original_v70_archive" --out "$ROOT/reproduced" --steps 1160 \
  --freeze "$ROOT/source/all-models-freeze-reviewed.json" \
  --test-receipt "$ROOT/source/prior-released-test-receipt.json" \
  --build-receipt "$ROOT/build-receipt.json" --native-reference "$ROOT/baselines/native68"
```

The model and earlier released test receipt are copied as immutable artifacts. The evaluator checks the prior receipt by digest only and does not use or inspect its score values; no sealed feature/label dataset is supplied. The rejoin baseline's original long receipt/trace is included to establish source identity, but the comparison reads only its predeclared first 1,160 rows and reports missing prefix meters explicitly. Timestamp, all-room occupancy, exact original source/model/hash, recorded native and applied target projection, actual utility and tail assertions all remain enforced.
