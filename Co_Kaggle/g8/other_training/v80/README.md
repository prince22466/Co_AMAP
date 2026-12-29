# V80 — minimum-service and deadline-aware recovery candidates

**Current notebook:** the exact physically evaluated combination of initial V80, minimum-service dry-cooling candidates, and deadline-aware recovery. SHA-256 `e001a3b3bd1ed6790968dd8894edc9416671a37f0231a6047ce6877ef1d47fd3`.

Both new candidate families are enabled in the research submission notebook. Early recovery compares the native action with minimum room-specific cooling and one-step deferral, using an arrival deadline from available schedule and completed public opening history, with existing V77 opening correction preserved. Native emergency and equipment paths remain in place. V78 and prior submission notebooks are unchanged.

On 4,109 matched Singapore 7 steps (seed 184271), mean loss was 0.005511389140 versus 0.005519148494 for V78 and 0.005518357500 for minimum-service alone. This is a 0.14% overall improvement on one development trajectory. Morning AHU electricity fell 4.60 kWh versus minimum-service; daytime electricity rose 6.05 kWh, with total 2.11 kWh lower. Aggregate discomfort fell 2.02% versus minimum-service, but first-opening worst excursion worsened from 0.492 K to 0.564 K. Not safety-qualified across buildings or an independent competition result. Keep the PR draft pending further testing.

See [deadline recovery research and exact rebuild](deadline_recovery/README.md), [physical aggregate comparison](deadline_recovery/physical_comparison.json), and [shadow summary](deadline_recovery/shadow_summary.json).

Rebuild the original pinned V80 with the command in the historical section, but save it as `V80-base.ipynb`; apply `python deadline_recovery/build_deadline.py --base V80-base.ipynb --output "submission-nb - Version 80.ipynb"`. The final notebook matches the exact tested hash.

The remaining sections describe the **initial** V80 experiment, preserved unmodified in substance as historical context. Its statements about no physical benchmark or no measured gain apply only to that earlier version.

# Historical initial V80 — passive-first and equivalent-service candidate research

Base: the exact V78 notebook (SHA-256 `f3dcc04e055b4e9ba49e3c33bddb82f20c9c8d0cfa6cf4acd6643c5a349f79cd`). V79's extra scoring risk is not carried forward. The scoring functions and native comfort constraints remain V78's.

## Two separately switchable hypotheses

- `V80_EQUIV_ENABLED=True`: propose at most two colder actual supply-air options (next lower legal grid point and cold limit) at the same modeled dry-cooling room-temperature response. For each room with native predicted next temperature T*, C = (idle − T*) / gain, and a' = C / (T* − S'). Map that heat-capacity airflow to a physically feasible coordinated AHU pressure and damper vector, checking float32 decoded service, capacity, minimum damper/peak, dry-cooling eligibility and duplicate commands. No new heating, emergency or reheat route is introduced. V78's unchanged robust scorer and acceptance gates decide. In the fixed-mixed-air dry-cooling model, coil thermal load a'(M − S') = C + a'(M − T*), so if M > T*, lowering airflow can also decrease chiller load. This is equivalent modeled thermal service, not equivalent ventilation or guaranteed true energy/comfort.
- `V80_PASSIVE_ENABLED=False`: an independently switchable research candidate proposes a whole-AHU OFF command only after native dispatch, for ordinary dry cooling with complete mappings, no opening/emergency/uncertain planner path, all served rooms inside V78's measured/pending/two-step uncertainty envelope, and no worse room-level predicted comfort or resource use under identical native continuation. If admitted, it applies the complete OFF command transaction. Disabled by default: occupied OFF response is not empirically qualified. The existing base `coast_off` remains intact. `V80_PASSIVE_AUDIT` can observe native OFF eligibility, guard, rank and bypass routes without enacting the additional OFF option.

## Public evidence and limits

The 4,109-step Singapore 7 archive (seed 184271) contained 4,611 occupied/running AHU decisions. 4,055 (87.94%) already used the minimum legal SAT 285 K; only 556 had any lower-SAT headroom. Headroom is not proof of feasibility. See `equivalent/audit_sat.json` and `passive/archive_passive_audit.json`.

Each AHU had 1,547 comfort/occupied decisions and only ten OFF commands. A stringent two-callback aligned zero-airflow/no-reheat evidence rule found zero occupied passive drift samples. Settled eco OFF samples were abundant; those cannot be assumed to predict occupied trajectories. A separately learned occupied passive response remains future work; V78's adaptive thermal forecast is used instead.

This is competition-simulator research, not a recommendation to stop real-building ventilation. No physical closed-loop V80 benchmark, hidden-test result, or Kaggle runtime validation is claimed. Native emergency and equipment protections are retained.

## Reproducibility

From `Co_Kaggle/g8/other_training/v80`:

```bash
python build_v80.py --base "../../submissions/submission-nb - Version 78.ipynb" --output "submission-nb - Version 80.ipynb"
python equivalent/test_equiv.py
python passive/test_passive.py
python passive/audit_archive.py --archive /path/to/authorized/archive --output passive/archive_passive_audit.json
python equivalent/audit_sat.py --archive /path/to/authorized/archive --output equivalent/audit_sat.json
```

`shadow_v80.py` runs archived public-input callbacks (no simulator state advancement). Provide paths to the exact notebook, repo with official simulator installed, and authorized trace, as well as a wall deadline. It reconstructs V78's policy state, checks exact disabled command parity at each timestamp, and forks at deterministically spaced/opening/midday/closing observations with both feature flags independently. `--audit-only` checks native OFF routes without enabling either variant. Shadow results are same-state selections only, never actual counterfactual loss or closed-loop qualification.

## Validation, Dec 29

- 13 deterministic unit tests passed (5 inverse, 8 passive). Standalone final notebook compiled and rebuilt byte-for-byte; SHA-256 `47e846943b07d390d5199188d2061d3dbe899a0b483074711a152944352189eb`.
- Initial candidate build: 4,109 exact V78 callbacks with flags disabled, and forked comparison at 143 sampled states. Zero changed commands with either or both flags enabled. The late-added read-only primary-route diagnostics were not in that loaded build; the saved initial hash and final hash are distinguished in `validation.json`.
- Final standalone notebook: all 4,109 V78 commands reproduced with features disabled and the primary-route audit enabled; a separate 950-callback exact replay compared all four flag combinations at 33 sampled states. No changed command on those samples.
- The full final primary-route audit exposes the actual barrier: of 4,903 scored AHU choices, OFF was unavailable through a nonfinite score in 4,699 (95.84%), selected in 195, and outscored in 9. These are native primary decisions, not necessarily final dispatched run bits. Additionally, 7,287 dispatches skipped low demand, 88 skipped recovery, and 49 bypassed through emergency. New passive envelope rejected 3,142 proposals; 68 were native-emergency rejects. These are overlapping path-specific counts, not a population-wide loss decomposition.

The results do **not** show V80 beats V78 or provide a safety-qualified new OFF decision. They show that the key next question is the validity/calibration of the *unforced* thermal forecast and native emergency/off veto, not simply making OFF a new action. Required next qualification: use actual simulator counterfactuals on same initial state with recovery/restart, then withheld buildings and weather. Keep V78 unchanged.
