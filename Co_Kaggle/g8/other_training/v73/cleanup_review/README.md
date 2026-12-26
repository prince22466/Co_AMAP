# Version 73 cleanup and planner validation review

## Scope

This updates only the current canonical `submissions/submission-nb - Version 73.ipynb` plus this compact audit folder. It deliberately does not change the separately developed V74 PR or the original V73 research fixture in the parent directory. Original V73 notebook SHA-256 `fad90ee364ac35ef9a73a31cf62d03eea8a44a9da67902b1cb5e83ee34640ae2` remains available as the pinned historical fixture for old experiments. Cleaned + reviewed canonical notebook SHA-256 `7e2828344cad1bacdea609ae455905249acaecbe075da48ea9d23d5177fd4321`.

## What was removed

263 original controller source lines removed (11 obsolete helper/function/class definitions, 16 unused constants, 27 redundant imports, three verified dead local bindings, obsolete doc/comments and the overwritten backend alias). This removes the old V72 inference implementation that cannot be selected by the final `V72Backend = V72TrajectoryBackend` binding. The active learned filter, reliability model, trajectory history, final V72 artifact, actuator dispatch, V71 storage transaction, public diagnostic methods, and all fallback/inheritance paths remain. Every removed definition/constant is checked by the AST pass: any references remaining outside removed blocks fail the build. Do not remove externally useful diagnostic methods just because they are not called in the notebook.

The only intended runtime change is the validated safety fix described below. It adds 14 lines; final controller source is 5,982 lines vs 6,231 before (net −249). Notebook metadata, markdown, server entrypoint and embedded V72 model artifact are unchanged. See `build-report.json` for line-level removal inventory and hashes.

## One concrete correctness issue

The V73 optional room planner previously combined plant-control indices into a set, which discarded duplicates. Raw metadata can also contain values that the native constructor casts to integers (bool, string, fractional or out of range). E.g., overlapping AHU pressure and SAT indices passed the optional mapping authentication, letting it issue room-specific planning even with ambiguous actuation.

The new validation checks raw temp, pressure, recirculation and water index arrays against the native parsed arrays; rejects duplicates, non-integer/boolean/string raw indices and out-of-range values. Optional empty arrays remain allowed. This prevents the optional planner from authorizing room-specific intent from such metadata; the unchanged native V72 controller handles the fallback. No actuator ranges, objective, model parameters or valid metadata behavior change.

## Verification

- Cleanup-only: three focused structural and real organizer gateway tests passed, including original artifact equality, deterministic rebuild, original/current command parity over 1,152 chronological synthetic calls with supported planning and reset.
- Combined notebook: existing eight planner tests plus two new plant-map regression tests. The new gateway test checks five malformed raw metadata subcases over 1,152 calls each and exact native fallback; the helper test checks out-of-range and optional empty arrays.
- **Nine** existing known development FIT scenarios × **2,592** actual physical simulation decisions = **23,328**. All action/observation/reward hashes, normalized loss components, meters, selected actor diagnostics, storage transaction checks, full room outcome arrays and 2,869 target-step receipts exactly match previously archived original V73. See `replay-summary.json`. These data are not an untouched holdout or proof that V73 is performance-qualified.

## Reproduce

From this directory, the original is `../submission-nb - Version 73.ipynb`, a preserved historical fixture; the cleaned canonical is in the submissions directory.

```sh
python build_reviewed.py "../submission-nb - Version 73.ipynb" reviewed.ipynb --report build-report.json
python clean_notebook.py "../submission-nb - Version 73.ipynb" clean.ipynb --report cleanup-only.json
```

For the focused cleanup-only test set `V73_ORIGINAL` to the historical fixture, `V73_CLEAN` to the generated clean.ipynb, `V73_TESTS` to the existing V73 historical research directory, `CO_AMAP_REPO` to the compatible simulator checkout, and `V72_FIXTURE_NOTEBOOK` to the exact V72 fixture. Run `python -m unittest -v test_cleanup.py`. For combined gateway tests, use a scratch copy of parent test_planner.py, causal_profile.py, planner_overlay.py and the old disabled notebook fixture, name the reviewed notebook `submission-nb - Version 73.ipynb` inside that scratch folder, copy test_plant_map.py there and run both modules with the same environment variables. The archived V73 test fixture/build pins are not rewritten.

For actual nine-case simulation, copy benchmark_nine.py and unchanged parent helper files v73_eval.py, v73_model.py, v73_metrics.py, protocol.json, soft_protocol.json into a scratch directory; use the verified prior FIT index and compatible local simulator. Use benchmark_nine.py --repo --fit-index --v71 --v72 --notebook --pin --arm reviewed_v73 --case --out. Run verify_replays.py against the existing original V73 receipts and new reviewed receipts; it publishes only aggregate checks and hashes, not the private raw step-by-step traces. Historical PR #309 and V74 research continue to reference the preserved original notebook.

No additional concrete V73 planner defects were identified in this audit; no claim that all possible runtime bugs or unseen-building performance are certified. No V74 submission changes.
