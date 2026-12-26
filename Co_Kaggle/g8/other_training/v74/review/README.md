# V74 pooled controller: code review and corrected research notebook

**Use [reviewed.ipynb](reviewed.ipynb) for further V74 research.** The original [pooled research notebook](../day_planning/fusion/pooled_deadline/pooled_research.ipynb) and its benchmark remain immutable historical evidence. This review does not install a canonical submission or change any other version.

## Findings and corrections

- **Plant mapping:** the inherited V73 map validator deduplicated plant indices through a set and concealed alias/integer-cast errors. A synthetic organizer gateway with an aliased SAT/pressure command incorrectly enabled the original planner. Validate the raw plant indices, ranges, exact parsed indices and uniqueness across equipment roles. The V74 optional layers now abstain on malformed mappings. This is the same narrow guard reviewed separately for V73 (#311); the underlying native metadata parser is not rewritten.
- **Optional recovery fault isolation:** the rolling learned recovery overlay could propagate a forecast exception through the organizer's `PolicyAgent` and terminate an action. Catch errors only in optional recovery/room layers, reject invalid/NaN/reversed learned thermal intervals, and retain each layer's untouched predecessor targets. A failure latch prevents subsequent dependent recovery layers at that decision; temporary target edits cannot partially commit in the multi-AHU shift calculation. Pre-opening and eligible post-opening injected exceptions returned the same legal actions as abstaining from optional recovery. Native controller, equipment limits, storage safety, trained weights and regular behavior are unchanged.
- **Arrival-history validity:** a duplicate clock ignored by the independent rolling-arrival bank could retain stale completed-day evidence after V72 reset; a fractional aggregate could be interpreted as a first arrival. Reject duplicate/invalid clocks and noninteger public headcount (using the original V72 count validation) and clear the parallel bank. Synthetic chronological gateway regressions reproduce the original defects and verify the reset.
- **Evaluation bookkeeping:** [historical benchmark audit](benchmark_audit/README.md) independently reproduces all three matched comparator summaries and their original SHA. The old opening helper counted 62 rather than 59 uncensored first arrivals. The extra three have zero discomfort, so the first-hour person-degree-minute reduction is unchanged. The audit enforces exact comparator identities. The old `active_target_steps` is a legacy diagnostic (19 steps recorded); it is not the number of V74 recovery interventions. The new audit keeps historical outputs immutable and exposes the correct opening denominator.

## Verification

- **9 focused combined gateway tests passed** via the organizer's `PolicyAgent`, including legal dtype/range, five malformed metadata cases, two optional prediction failures, second-AHU partial edit rollback, arrival history invalidation and normal multi-day parity. Three additional receipt-audit tests passed.
- **23,328 actual simulator decisions** across the same nine known development buildings: exact action, observation and reward digests, room outcome arrays, raw energy meters, terminal metrics, selected action history and tank checks. All cases match the frozen original. See [replay summary](replay-summary.json).
- The 12 embedded ridge models and 84-day prior were independently recomputed exactly using the six generated training and three stock-randomized calibration cases. The arrival mixture uses previous completed posterior profiles and current elapsed observations; no deployment-time future occupancy, weather, rewards, or evaluation labels were found. The room first-arrival CDF is a historical lower-envelope heuristic, not a calibrated guarantee. See [model receipt](recompute_report.json).
- The historical result therefore remains the same on these cases: mean loss 0.00865671164427 → 0.00741298561435 (−14.3672% vs V73), E +0.7782%, C +1.0795%, D −79.2851%; zero of nine jointly qualify and 146 strict tail metrics worsen. These are known FIT/calibration buildings, not independent/hidden evaluation; no competition readiness claim. No new optimization or tuning in this review.

## Rebuild and tests

From this directory (Python 3.12, compatible simulator dependencies):

```sh
python build_reviewed.py --original ../day_planning/fusion/pooled_deadline/pooled_research.ipynb \
  --patch safety.patch arrival-history.patch --out reviewed.ipynb
```

Compare output SHA to [reviewed.build.json](reviewed.build.json). Set `CO_AMAP_REPO`, `V74_ORIGINAL_NOTEBOOK`, and `V74_REVIEWED_NOTEBOOK` to the organizer checkout and the absolute original/reviewed notebook paths; run `python -m unittest -v test_v74_safety test_temporal` from `tests/`. The gateway stubs only the remote transport; actual notebook cells and organizer PolicyAgent execute. For historical audit run `python -m unittest -v test_audit_pooled` from `benchmark_audit/`.

For exact replay reproduction, use the existing pinned `../day_planning/fusion/benchmark_nine.py` with the reviewed notebook and new SHA as `--pin`, same FIT index and nine cases. Run `python verify_replays.py --original <historical-replay-dir> --reviewed <reviewed-replay-dir> --notebook reviewed.ipynb --out replay-summary.json`. The benchmark requires authorized local raw inputs; no step traces or occupancy labels are published. To reproduce the model audit use `python recompute_pooled.py --recovery-source ../day_planning/recovery --index <authorized-fit-index> --notebook ../day_planning/fusion/pooled_deadline/pooled_research.ipynb --out recompute_report.json` with the same numerical dependencies.
