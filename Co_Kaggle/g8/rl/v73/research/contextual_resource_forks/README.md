# V73 experiment C: actual matched-state resource candidate outcomes (rejected)

**Research evidence only; original V73 and V71 controllers unchanged.** This is an additive experiment after global V73 learned-control and bidirectional target-margin pilots did not meet joint resource/comfort criteria. Instead of perturbing a controller across an entire trajectory, this isolates a **single actually selectable resource candidate at an identical native state**, then follows native V71 through actual subsequent openings and 96-hour total horizon. No model was trained by this experiment because the preregistered support gate failed. No calibration, final independent data, submission, or 10% performance claim.

## Method and finite budget

The research template appends a passive observer to the original V73 zero-head template (exact V71 native action path). All learned heads zero, no occupancy, recovery, room target or boiler/retention optimizer change. Existing legal finite candidate menu and original V73 decoded same-run/shared-water/uncertainty/requested outdoor-air admissibility screen unchanged; enumerate only those actual native candidates that can be chosen by the bounded preference-box transform and inherited gain-floor check. No direct actuator bypass.

Four FIT controls (tr04, tr05, tr-transfer02, tr01) reproduced all historical exact V71 action sequences, actual reward/occupancy hashes, weighted terms, raw meter, every actual room/opening tail and storage/terminal inventory. Observer selected earliest eligible distinct public-day opportunities in first 576 decisions; at most two days/two seeded choices per state, not based on scored outcome or future labels. Only three supported states and five choices existed. tr01 and tr-transfer02 returned zero eligible support; no replacement or backfill.

For each of those five fixed choices, replay exact native reset/seed, prior public observation hash and action prefix, native projected menu and actual causal model state digest, then allow one challenger on a single AHU. Actual emitted other AHU/global plant/tank/discrete command bytes match native, packed water valve nonincrease and identical local maximum. The reviewed extra guard requires actual selected V71 transaction record non-None/unmodified/gap0 with actual=reference=raw measured=actor context=anchor measured, native=issued=encoded native/fork tank command. Every reviewed fork has a direct actual selected storage-tie receipt. Anchor storage support is source-backed from exact native preparation/finish, all 1,152 actual snapshots recorded, no invalid/clock faults and no modified transaction event before any frozen state; this is not fabricated historical per-step snapshot.

After the single intervention every subsequent decision uses native V71, so endogenous thermal/model changes and rebound are actual causal consequences, not invented independent labels. Evaluate through complete actual next opening(s) and 1,152 ticks total. All 9 trajectories completed: four anchors + five reviewed forks = **10,368 actual scored legal gateway commands**, no new storage faults, no unsafe worker abort. Each fork made a real different selected gateway action at its specified decision. No unrelated intervention, no new sampling.

## Exact scored outcome

Primary gain is (actual native continuation loss − actual candidate continuation loss) / actual native continuation loss, summing actual weighted E+C+D from the intervention at t through 1,151 inclusive. Identical prefix is excluded. Positive gain is better. Full episode gain is separately reported in the independent formula audit; different denominator includes an identical prefix.

Preregistered qualifying contrast: ≥0.1% actual continuation gain; lower weighted energy **and** carbon; actual discomfort and raw electricity+gas kWh nonincrease; no exact per-room, whole-window, aggregate actual opening or each-opening×room peak/count/degree/person-degree regressions; complete subsequent actual opening, physical guard safe; verified modeled delivered OA nondecrease across all rooms. Require at least 4 meaningful jointly qualified contrasts over ≥2 building geometry IDs AND ≥2 climate families before any new selector fit.

| Native FIT context | Exact selected candidate | Actual continuation loss gain | Weighted E, C, D direction | Strict tail failures | Modeled actual OA nondecrease | Qualification |
|---|---|---:|---|---:|---|---|
| tr04 t57, AHU1 ordinal | 6→3 | −1.097394565% | E↑ C↑ D↑ | 5 | pass | fail |
| tr04 t290, AHU1 ordinal | 7→4 | −1.998982012% | E↑ C↑ D↑ | 8 | pass | fail |
| tr04 t290, AHU1 ordinal | 7→6 | −1.999759530% | E↑ C↑ D↑ | 8 | pass | fail |
| tr05 t328, AHU0 ordinal | 9→5 | +0.192588467% | E↓ C↑ D↓ | 25 | pass | fail |
| tr05 t328, AHU0 ordinal | 9→10 | 0% | exact parity | 0 | pass | fail (no benefit) |

**0/5 meaningful jointly qualified across either climate or layout.** tr05 9→5 is the only nominal loss gain above materiality. Its raw energy falls by 0.00062447 kWh, but carbon rises by 8.27045e-9 weighted mean, and actual subsequent opening hot room-step count rises 1→3, worst hot peak .0066528→.0174866 K. Exact strict tail gate fails. tr05 9→10 emits a different gateway action yet actual normalized weighted terms, raw kWh, tails and all subsequent decisions are identical. These are not useful positive safe labels.

All five storage and delivered-air verification passes are independent of score. Official reward zone airflow is actual cap-projected modeled VAV flow, area-weighted when needed. For each mapped room, modeled delivered OA is reported capped room flow at the actual intervention's reward interval × complement of normalized (protobuf float32) clipped recirculation × actual same fan run status (zero for off AHU). Fork recirculation and run are passively read from the actual simulator physical device after env.step; physical VAV/AHU room mapping checked against public metadata. Anchor applied recirculation is deterministically reconstructed from exact emitted command and pinned normalization/setter/config cap .7, not a directly logged anchor recirc sensor. All 5 have valid comparisons, strict zero-tolerance no room decline. Minimum room OA delta is 0 for four forks and +.034471600215638 m³/s for tr05 9→5. This is a result in the pinned simulator, not a field ventilation/IAQ promise.

## Delayed consequences identified by actual matched state

The tr04 t57 challenger genuinely saves E/C on the single intervention; immediate weighted E/C deltas −.00035191439/−.00008379091. However native continuation later changes 600 gateway decisions and adds +.01028379929/+ .00237946898 E/C weighted term sums after that single action, overwhelming the immediate saving. Total raw electric rises .847453 kWh, gas falls .023359 kWh, net raw increases .824094 kWh. This confirms why same-step cost/service qualification is insufficient.

The two t290 tr04 options have exact equal later continuation weighted term differences across alternatives; each produces 487 later different native commands, roughly +1.234 kWh electric rather than substantial gas change, and 8 strict tail failures. The main effect is after the first actual subsequent opening. Not evidence of two independent broad policies; both share the same starting state and effectively same subsequent trajectory. tr05 9→5 initially increases E/C, later improves aggregate D but has next-opening tail rebound; 299 later decisions differ. tr05 9→10 has zero later changes or scored effect. These actual matched-state contrasts are stronger than global residual-policy comparison for attribution of a single intervention and its entire native continuation. They do not prove all resource controls are impossible, but support stopping this particular sparse candidate-selector campaign.

## Verified evidence, limitations and reproducibility

The authoritative result is SHA 237f54d4c0d571d12041a5d7422945a25f666fc57c6e39185dd4d9c6860e91bb, reproduced exactly by independent local data-only replay SHA 318d1eb1c309f55184e4a1a75bdea70c151a90066093f3fe07125b7ce48fa13b. A second independent formula audit (no collector or reviewed-driver import) SHA b1378f9af975e420722fa660e84dab73c1dab62340b7455981fa3f151b51e09d checks each original action/trace/receipt/label and exact actual interval denominator, physical recirc/run/airflow mapping and primary/full loss metrics. No rerun or model/action/source modification. Earlier provisional path/report is not present in the selected workspace and is not used; no unverified preliminary figure is reported.

- results/anchor-parity.json and results/result.json: actual exact anchor parity and aggregate reviewed per-case outcome, storage ties, modeled OA and strict tail counts/magnitudes; no original raw per-step arrays.
- results/independent-formula-audit.json: independent actual interval/phase sums and action differences, receipt and trace hashes, primary versus full episode score arithmetic.
- results/data-only-verification.json: byte-level replay of actual trace/receipt and all strict qualification.
- results/frozen-plan-summary.json: compact five-event records, full immutable local plan SHA and causal-menu hashes; no observation/action prefix arrays.
- results/LOCAL_EVIDENCE_DIGESTS.json: exact local artifact SHA/byte counts, not content. Raw local anchor/fork command, reward, occupancy and thermal arrays remain locally retained; see ARCHIVE_STATUS.md. Do not retry denied raw artifact publication or encode it into text.
- contextual-lock.json, contextual-protocol.json, reviewed-fork-lock.json preserve exact registered role, source, zero checkpoint, anchor/plan and added guard/materiality pins.
- build_contextual_template.py, contextual_overlay.py, collect_contextual.py, reviewed_forks.py: exact original research source and reviewed fork checks. Separate new research template v73-contextual-template.ipynb, not root V73 production notebook. The original model and evaluator are included by exact source hashes. The strengthened prospective per-opening×room gate matches bidirectional research.
- 32 pure/technical gateway/guard tests passed (some independent anchor proof tests need actual locally retained evidence). No additional simulations were performed to review or package the result. PREREG.md is the original prelaunch source/metadata-only design, not retrospective qualification.

With authorized local copies of the original anchor/fork evidence, the following commands replay historical **measured** evidence only (no simulator runs):

    python verify_contextual_results.py --anchor PATH_TO_LOCAL_ANCHOR --forks PATH_TO_LOCAL_REVIEWED_FORK --review-lock reviewed-fork-lock.json --out verified.json
    python audit_contextual_formulas.py --anchor PATH_TO_LOCAL_ANCHOR --forks PATH_TO_LOCAL_REVIEWED_FORK --out audited.json

To rebuild the research template from the original V73 zero-head template (not chosen nonzero notebook):

    python build_contextual_template.py --base ../../v73-template.ipynb --overlay contextual_overlay.py --out rebuilt-context.ipynb --receipt rebuilt-context.json

The experimental new template SHA is 24ff1114b586741fdc11aa6c4ce8c386b3742ee8a6b5fcbdb12fcaf024dbff17. Exact actual generated FIT role paths/weather/seeds are in original V73 FIT package; repeating actual simulator after path relocation would need separate mechanical FIT metadata re-registration and approval. No independent role files or data distributed. The contextual campaign terminates under original preregistered minimum-support rule; do not fit a selector or sample replacements from these data.
