# V74 reviewed controller: dead-code cleanup

**Latest V74 research notebook: [cleaned.ipynb](cleaned.ipynb).** Based on the [reviewed notebook](../reviewed.ipynb), not a newly optimized policy. All earlier experimental notebooks, exact review pins and results remain immutable. No canonical competition submission is installed.

## What changed

- **288 net controller source lines removed (7,408 → 7,120)**. Remove 12 obsolete top-level functions/classes (old V72 feature/forward/inference backend and its helpers, rejected V73 hard-arrival helper, unused V74 `day_reservation`) and two unreferenced private methods (`Version23Policy._plan_ahu`, `V71TankSafety._supported`).
- Remove 17 unused configuration constants, a shadowed backend alias, 30 duplicate imports, three write-only state fields (four assignments), obsolete documentation and unused local bindings. Remove two unused private helper parameters with their single active callsites adjusted. `finite_candidates` names the active numerical mask, distinct from the removed old `finite` helper.
- Keep the active V72 trajectory posterior filter, rolling thermal model, arrival prior, V74 room first-arrival CDF/recovery ETA, thermal readiness, service dispatch, legal action guards, V71 storage transaction and all useful public diagnostics. Preserve the trajectory SHA constants consumed by historical extraction tools. All model coefficients, retained constants and activation flags are identical; no training or tuning.

## Verification

- Deterministic reconstruction, identical active model AST constants, absence of removed symbols and preserved public diagnostic interfaces: 3 static tests passed.
- Re-ran the existing 9 organizer PolicyAgent gateway regressions against the cleaned notebook, including malformed mappings, recovery failure/latch paths, malformed/invalid forecast and arrival data, multi-AHU fallback, and valid multi-day parity: all passed.
- **Nine × 2,592 actual decisions = 23,328**, exactly paired against the previously reviewed V74: all emitted actions, observations/rewards, room outcome arrays, raw energy meters, terminal metrics and selected tank/history checks identical. See `replay-summary.json`. No fresh test/generalization claim. The earlier −14.37% known-development aggregate is unchanged, with increased E/C and zero joint acceptance. The legacy `active_target_steps` is not a V74 intervention count.

## Reproduction

```sh
python cleanup_notebook.py ../reviewed.ipynb cleaned.ipynb --report cleanup-report.json
```

Compare SHA-256 with `cleanup-report.json`. For static tests set `V74_REVIEWED_NOTEBOOK` and `V74_CLEANED_NOTEBOOK` to the absolute two paths and run `python test_cleanup.py`. For the gateway tests use the prior `../tests` regression suite and set `V74_ORIGINAL_NOTEBOOK` to the frozen original pooled notebook and `V74_REVIEWED_NOTEBOOK` to this cleaned notebook (the tests intentionally reproduce defects on the initial original). Details in the prior [review README](../README.md).

Run the existing `../../day_planning/fusion/benchmark_nine.py` with the cleaned notebook/new SHA, the same authorized FIT index and nine cases. Verify against prior reviewed receipts: `python verify_cleanup_replays.py --original <reviewed-replay-dir> --reviewed <cleaned-replay-dir> --notebook cleaned.ipynb --out replay-summary.json`. Only aggregate receipts and source are included; local raw outcomes/labels are not shared.
