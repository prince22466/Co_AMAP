# V74 development: marginal service-cost decision (independent ablation)

**Status: no accepted controller.** V72 occupancy prediction/admission is intentionally untouched. We removed V73's unconditional positive readiness target tightening as an intervention, retained its causal history/urgency/support and tank guard, and tested optional signed service hypotheses against the actual native dispatch. No future measured occupancy, weather, thermal states or reward were available to the policy. All testing uses four previously exposed development FIT cases only, nine days (2,592 steps) each. These are engineering trials, not a held-out evaluation or competition score. No neural or RL model was trained here.

## Design

1. Call native AHU dispatch on native V72 bands first, retaining normal run decisions and emergency rules. The currently running native action is the explicit comparator. No candidate can switch AHU status or deliberately introduce new room demand on the first action.
2. V73 causal urgency and V71 online thermal gain/memory/sigma create hypotheses; native bands are left unchanged. Round 1 considers the former V73 tighten action and signed trim/midpoint toward the true comfort edge using existing adaptive uncertainty margin, preserving native vacancy masks. Existing full AHU candidate builder and physical projection generate actuators. Each candidate is scored under the **same native continuation target bands**, not its own narrower/wider bands. No pre-opening service change in this trial.
3. Score predicts fan, compressor, heating and pump resource components plus native comfort/terminal cost over the native horizon. The two optimistic/pessimistic perturbation corners include native online sigma for drift, return-air perturbation and a first-step current/target water bound. Compare per-corner and per-room cold/hot modeled true-comfort excursions across the whole occupied horizon, including admitted vacant rooms; no increase allowed. Separately require no increase in worst modeled electricity and heating resource terms and sufficient native score gain. These are **heuristic model bounds**, not calibrated coverage guarantees, and future continuation is native approximate thermal model, not actual simulator.
4. AHU candidates act jointly across all rooms in a unit. Shared HWS first-action safety proxy: require both sum and max absolute valve openings for this AHU not to increase; if all accepted AHUs satisfy these monotone constraints and other AHUs are unchanged at that state, shared sum(v) * max(v)^2 proxy does not increase before final normalization. This does **not** solve joint multi-AHU optimization, infer actual pump curves, or bound later global changes. Use representable float32 air commands in the score and leave final common water pressure formation to native parent. The read-only evaluator checks actual shared float32 pressure/valve projection against this proxy for selected cases and records mismatches, rather than asserting the surrogate is an exact physical guarantee. No candidate is promoted.
5. Round 2 adds direct equivalent-flow pressure trim, plus common warmer SAT preserving nominal heat exchange at fixed airflow. Round 3 adds inverse heat-balance warmer SAT with additional airflow for cooling rooms, never deliberately reducing native airflow. It enforces native normal pressure limit, AHU capacity, actual/nominal tank feasibility, fixed recirculation, room net thermal balance, and the same round-1 score/comfort/resource gates. New breakpoint candidates use existing SAT grid and analytically derived upper/midpoint. These are mathematical proposals, not learned actions or city-specific exceptions.

## Results

| Round | 4-case actual decisions | Distinct modeled alternatives | Selected first-actions | Mean total loss vs V72 | Qualification |
|---|---:|---:|---:|---:|---|
| 1 | 10,368 | 9,863 | 0 | exact (0%) | none |
| 1 audit | 10,368 | 9,863 | 0 | exact (0%) | none |
| 2 | 10,368 | 9,863 | 0 | exact (0%) | none |
| 3 | 10,368 | 9,885 | 1 | −0.001941% | failed |

Round 1, its diagnostic re-run, and round 2 exactly reproduce V72's actual emitted actions, observations, every official reward/comfort metric, actual room results and meters on all four cases. Versus V73 that is −0.017846% mean loss, −0.085312% energy, −0.091162% carbon and +0.329603% discomfort. No marginal alternative improved the native starting behavior. Restoring V72 suppresses the original Fairbanks overspend, but is not a new improvement over V72.

**At the exact matched Fairbanks state t=1177** (first V73 intervention), all rounds retain the V72 action, different from V73; prior action/observation prefix and current observation match the V72 receipt. Therefore these trials do not repeat V73's +0.06562 kWh immediate gas and +0.000483 kWh fan change. No new resource optimization activated there. The native baseline remains tightly limited in that state.

### Gate accounting, all four Round 1 cases (reproduced exactly in Round 2)

Of 1,404 evaluated running AHU calls, 260 native emergency abstentions and 51 had no distinct prefiltered alternative. The other 1,093 comparisons contained 9,863 distinct alternatives. Sequential rejection in fixed order:

| finite/model validity | operating-resource | per-room cold | per-room hot | required score gain | accepted |
|---:|---:|---:|---:|---:|---:|
| 1,115 | 5,800 | 1,462 | 861 | 625 | 0 |

Independent overlapping failures: 1,115 finite, 6,364 resource, 1,783 cold, 2,949 hot, 9,840 score gain. Thus even without considering sequential safety screening, only 23 scored above the required gain hurdle; no such candidate passed the other joint guards. Fairbanks dominated by cold-path risk (954 of 1,027 sequential), Phoenix05 and Singapore dominated by resource and heat-risk. Diagnostics are proposal counts, not independent samples or actual simulator counterfactual labels.

Round 2 produced **zero** new direct pressure-preserving or fixed-air warmer-SAT rows after equivalent-flow and legality tests (all four). A native pressure lower bound or binding full-open damper, native air mixing limit, or non-reheated room preventing common warmer SAT can eliminate such alternatives; this run checked joint eligibility rather than counting a unique physical cause per failed row. It does not show general mathematical impossibility.

### Round 3: one genuine changed action, subsequently failed qualification

Of 22 inverse warmer-SAT/more-air proposals, 5 were in Phoenix04, 3 Phoenix05, 14 Singapore, 0 Fairbanks. One Phoenix04 candidate passed the model screening at decision 1252 with exact native V72 action/observation prefix. It changed eight room airflow/valve modeled outputs, one actual selected action, and 240 later continuation actions. Its case loss −0.015238%, energy −0.050992%, carbon −0.005792%, discomfort +0.000211%. Equipment energy over the resulting 9-day trajectory: compressor −0.120883 kWh, fan +0.038012 kWh, gas −0.003912 kWh, pump ~−4.45e−9 kWh. This is correlated closed-loop continuation, not a causal per-device total attributed only to that tick.

The actual emitted float32 shared hydraulic command matches reconstructed chosen absolute flow exactly in the selected step; no pressure-sharing proxy increase and no new water on/off status. Maximum absolute native pre/post-quantization flow discrepancy 1.119e−6, chosen 8.56e−12; no extra modeled shared sum/max valve use after quantization. The audit's air_changed_units field counts selected units whose pre-comparison command vector differs somewhere from final actual vector, **not** an isolated fan-only actuator count.

All other cases remain bit-exact V72. Across four equal scenarios:

| | V72 | Round 3 | Relative change |
|---|---:|---:|---:|
| Total loss | .011527255793 | .011527032028 | −.001941% |
| Energy | .003965447026 | .003965270163 | −.004460% |
| Carbon | .005601636993 | .005601589457 | −.000849% |
| Discomfort | .001960171774 | .001960172408 | +.0000324% |

Phoenix04 added no >2K occupied threshold crossing and no new tank faults; worst paired occupied deterioration .00012207K, yet 24 strict room/opening metrics are worse (opening peak .00009155K worse). Under the existing exact gate this is a failure, even though deterioration is extremely small. The benchmark checked every actual emitted action contract, true evaluation-only occupancy timeline, room metric, action-history contract, and tank transaction. Failed strict safety qualification means **do not promote**. No shared pressure, service-gain or physical safety claims beyond tested context.

## Reproduce

Use the exact reviewed V73 canonical notebook SHA-256 fad90ee364ac35ef9a73a31cf62d03eea8a44a9da67902b1cb5e83ee34640ae2, earlier V73 evaluator, compatible local simulator and existing authorized FIT index. Notebook is generated rather than duplicated. Each *_build.json pins original notebook SHA, overlay and builder. For each round use an isolated directory:

    # HERE = this source directory, WORK = writable isolated local directory
    mkdir -p "$WORK"
    cp "$HERE/build.py" "$HERE/benchmark.py" "$HERE/benchmark_audit.py" \
       "$HERE/audit_actuation.py" "$HERE/protocol.json" "$HERE/soft_protocol.json" "$WORK/"
    cp "$HERE/${ROUND}_overlay.py" "$WORK/marginal_overlay.py"
    python "$WORK/build.py" --parent "$V73" --out "$WORK/service.ipynb"
    # Compare service.build.json with the matching pinned *_build.json.
    export PYTHONPATH="$V73_EVALUATOR:$PYTHONPATH"
    # ROUND=round1 uses benchmark.py; all diagnostic / later rounds benchmark_audit.py.
    for CASE in tr-count01 tr-count04 tr-count05 tr-count07; do
      python "$WORK/benchmark_audit.py" --repo "$REPO" --v71 "$V71" --v72 "$V72" \
        --fit-index "$FIT_INDEX" --case "$CASE" --arm service \
        --out "$WORK/result-$CASE-service.json"
    done
    # Round2: cp test_round2.py; Round3: cp test_round3.py into its exact WORK directory.
    # python "$WORK/test_round3.py"

All test fixtures use mocked scores only for deterministic guard-unit checks: seven Round2 and eight Round3 checks passed (including direct equivalent pressure, heat inverse consistency, cold/hot/resource/gain vetoes, invalid native abstention). Actual benchmark is separate. Summarize.py reproduces the full aggregate using authorized previous V72/V73 receipts. Published JSON omits duplicate per-case summaries for gate1/round2 and most duplicated meters/tail detail. Private individual-step raw receipts must remain local, and are not included in this handoff. No external publication, hidden evaluation, or submission.
