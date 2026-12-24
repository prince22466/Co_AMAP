# V70 physical opportunity audit (development only)

## Reproduction and limits

The read-only `audit.py` analyzes eight historical **V68 train** archives; no holdout layouts or stations are accessed. Each output entry records the exact archive SHA-256, V68 notebook pin, configured seed/start and stock config hash. The archive is from the earlier C6 paired-value collector, not a new held-out score. `factual.jsonl` has normal candidate menus only, excluding emergency/other paths. All proxy estimates below share that limitation and exclude rebound. `native_trace.jsonl` contains actual simulator reward summands and modeled energy meters. Setup uses the original pinned git repository/collector and venv, not any changed simulator.

```
OPENBLAS_NUM_THREADS=1 python audit.py --archive /path/to/c6/train --repo /path/to/Co_AMAP > audit.json
```

Ideal timing calculation: each step's weighted energy and carbon reconstructed from its recorded kWh and the official price/carbon normalizers to <1e-6 relative error. It unrealistically concentrates the same purchased quantities at each carrier's cheapest step in the same window and holds discomfort unchanged. This is a fixed-energy timing bound only, not a controller or upper bound on all possible thermal-storage strategies.

| C6 case | Shifting-only ideal upper loss reduction | Same-service equipment-proxy reduction |
|---|---:|---:|
| Fairbanks1 / layout1 | 3.25% | 0.00% |
| Fairbanks2 / layout2 | 2.75% | 0.38% |
| Fairbanks7 / layout7 | 2.51% | 0.00% |
| Atlanta2 / layout1, Apr 4 | 4.99% | 11.96% |
| Atlanta5 / layout4, Oct 19 | 5.18% | 0.68% |
| Phoenix6 / layout2 | 4.79% | 0.00% |
| Phoenix8 / layout4 | 5.07% | 0.00% |
| Phoenix3 / layout7 | 5.17% | 0.00% |

Same-zone thermal delivery and outdoor-air-preserving equipment-proxy screen: let `T` be the mean predicted next temperature from V68's two uncertainty columns, `q` the mean net heat, `C` airflow heat capacity rate, `r` return fraction, `S=min(SAT, mixed)` and `B` water capacity rate. At fixed `T,q` the required reheat is `R=q-C(S-T)`, constrained `0 ≤ R ≤ B(350-S)` and `q ≤ C(308.15-T)`. For each `r∈{0,.175,.35,.525,.7,incumbent}` and SAT integer 285–305 plus incumbent, intersect these constraints and `C(1-r)≥C0(1-r0)` separately for every room. Choose smallest feasible common fan pressure peak (cap at normal 1.6), then each flow at least its 10% running damper floor. AHU capacity 18.5 m³/s. Keep incumbent in the comparison. Proxy prices cooling electricity (COP3.5), fan and reheat; omits pump, actual tank/timing and future response. Atlanta1 has 330 normal running menus; 15.51% cooling-only and 8.58% mixed proxy reductions. The warm experiment lane tests real closed-loop variants; the table does not claim their success.

Heat-only flow screen: fixed signed room heat, even with max discharge 308.15K, minimum running damper and required cooling in nonpositive-Q rooms, gives only .24%, .35%, .95% integrated same-Q flow headroom in the three Fairbanks normal-heat samples (317,749,637 AHU menus). Ignoring those constraints falsely suggests 51.1%,51.8%,12.5%. Nonpositive-net-heat zones already at min running damper account for 43.2%,41.5%,11.1% of airflow. This implicates synchronizing heating and coasting intervals—not simply resetting pressure—and requires proof of retained ventilation and room service. Native normal Phoenix cooling was already at min SAT (89.5%,93.6%,86.6% of modeled AC), min peak (99–100%), and predominantly outside warmer than return. These are models, not realized gains.

## Actual component meters: no-flow tank charging versus simultaneous conditioning

Atlanta1 April4–April5 exact 336-step base replay captured reward-component rates, signed hydronic coil thermal delivery by measured water temperature difference and actual water flow, and tank inventory. Diagnostic getter reads use the existing computed state only; no mutating supply sensor reads or simulator writes. All 336 actions, observations and raw electrical/gas meter totals match the archived baseline exactly. Reproduce:

```
python meter_replay.py --repo /path/to/Co_AMAP --collector /path/to/c6-research/collector --archive /path/to/c6/train --case va12 --out va12-meters.json
```

| Quantity | Value |
|---|---:|
| Gas boiler | 112.3145 kWh |
| Chiller AC | 18.1225 kWh |
| Fan | 9.4878 kWh |
| Hydronic pump | 0.000576 kWh |
| Positive measured coil thermal delivery | 17.9012 kWh |
| Chiller/reheat simultaneous ticks | 27 |
| Thermal opposition min(3.5×AC electrical kWh, positive coil heat) | 2.8696 kWh |
| Impossible loss ceiling if all opposing thermal service cancelled | 2.5633% |
| Gas with zero water flow | 61.2440 kWh (34.8874% of total weighted loss) |

Even the cancellation ceiling is unrealistic: separate zones may need simultaneous opposite service and cannot exchange it without hardware. The large no-flow gas is mostly actual tank sensible reheating after a commanded overnight cooldown, not necessarily waste. At tick 80 the command dropped 350→310 K. At tick 276, just before next opening, the command rose to 350 K again, heating from 310K. The measured tank reached 337.5K at the first heat-service observation and 350K shortly thereafter. The physically sensible route is to *retain* already-paid-for insulated tank inventory when previous heat demand indicates an upcoming need, rather than cancelling precharge and compromising comfort. This does not exploit the scorer or intentionally alter metering to reduce delivered heat. It avoids deliberate discard of sensible storage and prices extra shell heat loss.

## Isolated experimental controller

`tank_hold.py` appends one controller override; `build_hold.py` produces a candidate from the pinned V68 notebook. It uses no city/layout identity, hidden evaluator values, or future data. It requires observed lagged boiler, at least three measured cooldown changes, actual native water heat requests during current/past scheduled service, and a public recurring opening estimate. A simple Beta recurrence estimate combines positive requests and complete observed negative service days; incomplete no-heat days do not count as negative. The published default tank volume/insulation/film properties enter the sensible storage and shell-loss formula; observed cooldown rate, current inventory and upcoming public service time vary per building. The command at inactive-water steps is capped by the measured tank temperature (no additional heat precharge); unchanged if its predicted incremental shell cost exceeds avoided expected storage discard. Whenever native requests water heat, the original action is unchanged. This is an auditable physical learning/planning experiment, not end-to-end RL and not a production claim. The first frozen candidate SHA256 is `1a63ce295a4a9a41f2880a28674c20954d375a831700ab4d4e6b9f0d060313ce`.

```
python build_hold.py '/path/to/Co_AMAP/Co_Kaggle/g8/submissions/submission-nb - Version 68.ipynb' hold.ipynb
python replay_hold.py --repo /path/to/Co_AMAP --collector /path/to/c6-research/collector --archive /path/to/c6/train --case va12 --notebook hold.ipynb --baseline-meters va12-meters.json --out va12-hold.json
```

No holdout was viewed, no Kaggle submission, no changes to original notebook or simulator. The short development replay measures raw gas, electricity, weighted loss, comfort, occupancy and next-opening tails, and terminal tank inventory (no credit for hotter tank, debit if cooler). It cannot establish 10% cross-building improvement on the 8,640-step competition objective. It is an experiment to test first on matching development data, then distinct development cases before any independent locked full-episode panel. 

### Frozen development result 1: Atlanta1, exact 336-step C6 pair

**True paired local loss reduction 38.0679%, not a full-episode or leaderboard claim.**

| Metric | V68 | Independent tank retention |
|---|---:|---:|
| Weighted loss | .001711279626 | .001059831975 |
| Weighted energy | .000728917810 | .000578443302 |
| Weighted carbon | .000929772568 | .000468267942 |
| Weighted discomfort | .000052589248 | .000013120731 |
| Purchased gas kWh | 112.3145 | 49.2021 |
| Purchased electric kWh | 27.6109 | 27.7271 |
| Gas with no water flow kWh | 61.2440 | 20.5475 |
| Occupied cold/hot room-steps | 3 / 10 | 2 / 9 |
| Worst occupied cold/hot K | .265961 / .083374 | .053314 / .049103 |
| First following opening-hour worst cold/hot K | .265961 / .025970 | .053314 / .026428 |
| Terminal actual tank K | 350 | 350 |

All occupancy and time records are identical. The first changed action is t=83; 193 standby retention steps. No inventory credit was needed because end tank is identical. **Strict opening hot-maximum regression of .000458 K** and raw electricity +.1163 kWh are disclosed; not all individual gates have passed. Energy loss and carbon loss fall, total purchased energy falls 45.0% and full-window aggregate comfort improves. No tuning to remove this microscopic hot tail.

The published default 1.5 m³ reservoir has `C=1.74167 kWh/K`, `UA=.00625084 kW/K` and thermal time constant 278.6h. Retaining 38K of prior measured storage for 16h has an incremental shell-loss upper estimate of 3.80kWh; avoided expected reheat at recurrence probability 2/3 is 44.12kWh. This supports a physical retention decision without under-delivering heat. The measured result is for the pinned simulator, which models commanded tank cooldown, not empirical real-world savings from an otherwise passive, well-insulated boiler. Real plants differ in the rate and cause of inventory loss.

See `va12-hold.json` and `va12-meters.json` for actual per-step measurements and scores. The candidate source hash is `441fbdb5daff8b122c37f61a40d978d7dc39c3810070d7d8175c8cda88e10e10`.

### Exact archive regeneration input receipt

C6 source `residual/campaign6/collect_dense.py` SHA-256 `d17fa0c3e629df8c3db35586d68724d07e4730df325bb0ccdd83f399d633a523`; original manifest SHA `97282c118428ff9b312bcde48b72fe92508a1fa2856a78433f0169e0ddaa4226`. Directly regenerate only these stock development case IDs (do not launch blind campaign collection):

```
for case in vf11 vf22 vf77 va12 va45 vp26 vp48 vp73; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python /path/to/c6-research/residual/campaign6/collect_dense.py \
    --repo /path/to/Co_AMAP --data-root /path/to/Co_AMAP/Co_Kaggle/g8/competition_material/Data \
    --manifest /path/to/c6-research/residual/campaign6/manifest.tsv --case "$case" --out "/path/to/c6/train/$case"
done
```

The archived native action/observation/meter parity is separately checked by `meter_replay.py`, which imports the original config/digest functions (`collector/collect.py` SHA `3a60c44539d770bf08d385927b0b0ceaa7ca8c2ce043edc290cab2554827900d`). JSON receipts include byte hashes; native replay parity checks provide stronger trajectory proof than comparing filenames. Nine deterministic safety tests: `python test_tank_hold.py`.

### Frozen development result 2: Atlanta4, distinct October window

Unchanged source and notebook hashes. Baseline replay matched all 336 action, observation and electrical/gas meter records. The same-tick opposing thermal-service loss ceiling was only 1.08%; 55.59 of 152.57 modeled gas kWh burned without flow (20.03% of loss).

| Metric | V68 | Independent tank retention |
|---|---:|---:|
| Weighted loss | .001797993744 | .001365834466 |
| Weighted energy | .000890883093 | .000785581779 |
| Weighted carbon | .000897046341 | .000576216902 |
| Weighted discomfort | .000010064310 | .000004035785 |
| Purchased gas kWh | 152.5687 | 86.8336 |
| Purchased electric kWh | 58.2346 | 58.1953 |
| Gas with no water flow kWh | 55.5894 | 23.6722 |
| Occupied cold/hot room-steps | 1 / 38 | 0 / 37 |
| Worst occupied cold/hot K | .151886 / .041046 | .000000 / .041077 |
| Following opening-hour worst cold/hot K | .151886 / .013519 | .000000 / .013641 |
| Terminal actual tank K | 350 | 350 |

**24.0356% paired developmental loss reduction**, all three weighted terms lower, total raw gas+electric lower (and both individual carriers lower). All occupancy and time records match. First action change t=75, 201 hold steps. Strict worst hot increases .000031K overall and .000122K during next opening; no adjustment to remove such tiny development-specific tails. No promotion claim. Exact logs: `va45-hold.json`, `va45-meters.json`. Reproduce the two short runs with previous commands replacing `va12` by `va45` in case/output arguments.

### Longer factorial anchor (frozen candidate; common with warm-control lane)

`run96.py` is the warm lane's identical stock simulator runner except a separate scratch output location, imported identical service diagnostics (`warm_audit.py`), side-effect-free gas-with-no-water-flow sum, and tank hold activation count. Common case: `building_train_1/atlanta_2`, April4 06:00, occupancy seed440031, convection seed440032, 1152 consecutive 5-minute decisions. Candidate remains exactly `1a63ce...313ce`. Reference V67/V68 and equal3/combined runs use the same common seed/config; compare matched config hash, start inventory and occupancy hash. Command:

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONWARNINGS=ignore python run96.py a1audit hold 1152
```

This produces `runs/a1audit-hold-1152/{receipt.json,actions.json,config.gin,progress.json}`. An independent cold Fairbanks test is owned by the recovery agent; no candidate thresholds are changed. Do not equate any four-day/local win to official full 30-day generalization.

Audit JSON naming note: `outdoor_sensible_cooling_as_fraction_of_reheat_proxy_all_running_modes` is the summed nominal outdoor sensible cooling on *all* running modes divided by summed nominal reheat. It can exceed 100% in mild climates because it includes useful outdoor-based cooling, and is **not** an estimate of heating waste or attainable gas reduction. The fixed-signed-Q heat-only screen is the relevant constrained diagnostic.

### Independent cold frozen test: Fairbanks1, Oct10–Oct11, 339 ticks

Recovery lane separately replayed `vf11` with seed786271 and exact original 339-tick archive. Frozen hold candidate took **zero** hold steps; all actions matched. Loss .00400482157074669, E=.0010607624849391095, C=.0029354014830900066, D=.0000086576027175735 for both, gas 404.3179187 kWh and electricity 9.4158135 kWh. Same 5577 occupied room-steps, 29 cold/4 hot, worst .0796509/.0137329 K. Following opening hour 128 occupied room-steps with zero cold/hot tails, final tank350 K both. Native used constant350 K water target, so the retention intervention properly abstained. No general cold energy saving claimed. Independent receipts `cold_check/vf11-{meters,hold,audited}.json` with `summarize_vf11.py` and `replay_hold_vf11.py` in that directory. Original controller/source hash unchanged.

Equal-case mean over the three above selected **short development** windows (not a blind/full evaluation): .002504698313→.002143496004, −14.4210%; weighted energy −9.5419%, carbon −16.4279%, discomfort −63.8007%, raw gas −19.2539%, electricity **+0.0808%**. The combined purchased-quantity measure decreases, but this selected panel is not representative evidence of city/layout-general 10% performance, and small hot-tail regressions preclude the strict per-tail qualification.

### Completed 96-hour factorial on the exact common anchor

All five receipts (V67, V68, equal3, hold-only, combined) matched config SHA `16d468a2591167864ef02bb54117b352d1741ff96ebd635e66a7250c8f072c37`, occupancy SHA `6a7c994de9c09d63e37e23bd03e797157aae95937580e27be5ecce2eec2a90a6`, date/seed/1152 steps and initial thermal inventory. V67 and V68 also had identical actual action digest and weighted scores. The four-arm factorial (with V67 redundant native check) is in `factorial.json`, generated via `factorial.py` with raw receipt hashes from each lane.

| Arm | Mean loss | Relative to either V67/V68 | Raw gas kWh | Raw electric kWh |
|---|---:|---:|---:|---:|
| V67/V68 | .001398942929 | — | 218.5062 |128.1636 |
| equal3 only | .001395186632 | −0.2685% |217.8197|127.8585|
| hold only | .001028892802 | **−26.4521%** |89.7312|127.5828|
| combined | .001025079966 | −26.7247% |89.2519|127.1822|

The standalone hold arm realizes 98.98% of the combined absolute gain; the factorial interaction is −5.65e−8 mean loss, effectively additive on this single anchor. Prefer standalone for clarity and lower complexity unless independent evidence justifies the extra inverse allocation.

Standalone hold vs native weighted energy .000779112376→.000685584387, carbon .000614002338→.000338504338, discomfort .000005828215→.000004804077. All 16,869 occupied room-steps match. Cold/hot counts 1/32→1/31, global worst cold/hot K .0133667/.2364197→.0058899/.2112732. Each 06:00–10:00 clock-window weighted discomfort and cold/hot counts were no greater than native; the second opening interval has hot count5→4, other counts match. Cumulative hourly receipts cannot establish exact individual-arrival or per-window maximum tails. Those limits and the tiny short-window maxima regressions are why an independent full episode safety verdict is still required. Equal3 alone increases cold count1→2. No promotion or official claim.

Both baseline and standalone finish with the same actual 350K tank and zero tank storage difference. Candidate has +.19047kWh air/wall and +.29066kWh slab sensible inventory versus baseline; no savings from lower final thermal carry. Candidate reports 348 hold steps. Short-test actual water flow is zero on *all* activated ticks: Atlanta1 t83–275, Atlanta4 t75–275, with held setpoint and measured actual tank 348.5K throughout. Long-run hourly hold snapshots similarly show 348.5K measured, 348.499999K normalized backdecoded command. This is measured storage retention, not new precharge. Exact 96-hour no-flow gas total was not serialized in the long-run receipt; the short meter receipts provide the direct no-flow reconciliation. No unsupported 96-hour no-flow total is inferred.

Use `factorial.py --v67 <warm/v67 receipt> --v68 <warm/v68 receipt> --equal3 <warm/equal3 receipt> --hold runs/a1audit-hold-1152/receipt.json --combined <warm/equal3_hold receipt> > factorial.json`. The three tested short windows and this smooth four-day result justify experimental V70 and a frozen independent full-episode test; they do not prove the requested general 10% reduction.

Restore full raw receipts and their original SHA-256 using `python ../../evidence.py --unpack`. The selection is now standalone V70, frozen at the original measured digest; no independent full-panel claim yet.
