# V73 historical RL residual experiments

**This directory now preserves the historical reward-trained RL residual, not the current submission notebook.** The current Version 73 notebook is the causal forecast-conditioned planner built on V72 and corrected V71. It is documented in [other_training/v73](../../other_training/v73/README.md). Its [oracle and planning handoff](../../other_training/v73/research/day_planning_handoff/README.md) records the 16.33% oracle result and other investigations. The causally usable model failed the strict performance qualification conditions on known FIT: it was essentially tied with V72 and had material individual room-tail regressions. Neither approach is a recommended submission. The original source, checkpoint, builder and experiment record below remain unchanged and retain their original semantics. The historical notebook is available at [the original corrected-parent PR commit](https://github.com/prince22466/Co_AMAP/blob/1af39c0fa7430cd43487980c6216add6e8cfd707/Co_Kaggle/g8/submissions/submission-nb%20-%20Version%2073.ipynb).

---

# V73 on corrected V71 — research-only compatibility update

**No new performance claim; the transferred checkpoint remains unqualified.** The current standalone [Version 73 notebook](../../submissions/submission-nb%20-%20Version%2073.ipynb) extends the corrected exact V71 notebook SHA-256 `6157baffd5a6fd5fa46d7160671834e8b180a3236fa0c0f887f8feef4ddea456`. Standalone V73 SHA-256 `e9b3987e26f2574942b0be1ef2d0aa8164182ec85eee167a6cb2489591506936`. The original V73 training ran on historical V71 e119, not the corrected parent. Its selected parameter SHA-256 `56dfc56630c4ac684500df3cebcae24ffcab4b4192eb067b86cfe86bbcbba9ec` and original checkpoint `0ee85e59d6aad57819d22506be34dc3423c7e4da5a3a571859872ede4a752514` are **unchanged**; the corrected builder deliberately validates the original checkpoint's **historical** parent pin, transfers exact weights, and does not relabel or retrain them. Neither the old rejected model nor this compatibility update meets a deployment/competition acceptance gate.

## Small compatibility guard

Corrected V71 validates current measured slew contradictions inside its existing single `storage_safety.prepare()` call. The original V73 only observed the prior fault flag before that transaction; a newly detected contradiction or lost reference could otherwise leave a stale residual-enable decision. [v73_parent_guard.py](v73_parent_guard.py) observes the result of the **same single** corrected-parent `prepare()`, then blocks V73 residual inference for current invalid observation, newly detected contradiction, fault/unverified hold, or actual/reference difference. It does not duplicate preparation, mutate the V71 measured state, change the original learned model/projection source or parameters, or issue another command. The corrected V71 action remains the fallback, including through rollback. Native emergency and storage authority are retained.

## Measured compatibility verification (technical synthetic gateways only)

32 pure/organizer gateway/optimizer/evaluator regressions pass. On targeted seeded physical observations, updated V73 abstains in the same decision as newly detected native stall or sticky retained-surplus fault (one prepare call), exactly preserves corrected V71 typed action and storage reports on those steps, and the zero head matches corrected-parent behavior including 5 K uncertainty-boundary denial and a genuine supported tiny hold followed by immediate compensated active service. The baked selected checkpoint exactly matches injection of the same original frozen weights over 40 legal gateway calls; weights remain immutable. A deliberately nontrained nonzero technical excitation changes 23/24 lawful commands, proving integration. The actual transferred selected checkpoint probe changed **0/144** synthetic gateway commands despite 131 supported calls and 58 changed room-target opportunities; this is not evaluation performance or evidence of improvement. No actual FIT episode, simulator, CAL/final independent role or Kaggle run was performed on the corrected-parent notebook. See [verification](results/corrected-parent-compatibility.json), [test receipt](results/corrected-parent-tests.txt), and [standalone build receipt](results/corrected-parent-build-receipt.json).

Build the corrected notebook with exact parent and historical selected artifact:

```bash
python build_v73.py --base '../../submissions/submission-nb - Version 71.ipynb' \
  --checkpoint checkpoints/selected.json --output rebuilt73-corrected.ipynb --receipt rebuilt73-corrected.json
CO_AMAP_ROOT=../../../.. V73_PARENT='../../submissions/submission-nb - Version 71.ipynb' \
  V73_TEMPLATE=v73-corrected-template.ipynb python -m unittest -v \
  test_v73_model.py test_v73_gateway.py test_v73_train.py test_v73_eval.py test_v73_corrected_parent.py
```

The original zero-head template, training/evaluation source, original checkpoint/locks and all earlier research results are preserved as **historical e119 provenance**. The unchanged historical trainer and evaluator pin the old parent and do not authorize any corrected-parent run. To verify the original full 46-artifact FIT package and exact historical training replay, use immutable [original V73 research snapshot commit `3656b5a…`](https://github.com/prince22466/Co_AMAP/tree/3656b5a432b3fe1a9ccf0bc7fb514f456ce849a4) (including original parent and notebook), not the changed canonical corrected notebook or builder. See [release notes](RELEASE.md). A fresh corrected-parent training/evaluation protocol would need separate review and re-registration. Existing V73 experiments B and C also remain historical and are not retuned or reinterpreted here.

---

## Historical report on the original e119 parent (unchanged measured evidence)

# V73: structured reward-trained residual behavior on V71 e119

**Experimental research, not a proven competition improvement.** Directly extends the selected V71 e119 controller (`e11944fc6b5963f2ae109aec642249a5d5264f34765626df9fb88d6100594b23`) and does not depend on V72 occupancy. Native occupancy, emergency logic, competition bounds and the exact V71 measured-water storage transaction remain authoritative. V71 itself is an experimental parent; do not treat it as a guaranteed safety certification.

## What the shared model learns

The 588-parameter NumPy neural policy contains shared 6-neuron room, AHU and building-plant encoders with mean/max pooling. Inputs are 20 per-room, 12 per-AHU, and 16 global **public causal** features: native current/idle thermal forecasts, measured room and lagged response, learned gain/memory/sigma/innovation, native target/demand and vacancy confidence (with availability flag), prior actual emitted normalized actions, outdoor and return proxy, modeled flow cap, actual measured tank and observed slew, native schedule/headcount/holiday context and clock. Feature IDs and private room occupancy labels are excluded. Room encoder naturally supports different geometry sizes, AHU count and room ordering. Native response forecast from command t is aligned with actual scored state and delayed gateway measurement t+2; no future weather, meter, occupancy sequence or reward is sent to the model.

Outputs: two signed room-target corrections; five AHU resource preferences (SAT, recirculation, fan pressure, total air, reheat) and five shared plant-context resource preferences. All bounded by tanh. Exact zero-head initialization is the original V71 action path, not a hand-designed policy. Current conservative projection can tighten native active targets or an already-started recovery guide toward the true comfort band, never relax a native setback or change the occupancy classifier. This is a deliberate restricted experiment: **not a fully learned end-to-end controller**, no learned water-storage command or direct binary switch override.

The resource head proposes one bounded continuous interpolation of existing legal running native parameter tuples and can adjust selection among finite native candidates. Original native menu costs are computed separately; extra row cannot numerically alter native reference scores. External eligibility requires same running state, no increase total AHU flow, no reduction any room requested outdoor-air under a common cap, unchanged per-AHU effective valve maximum and no extra per-room water request, actual-vs-virtual tank equality, exact original native feasible/decision guard and same-step cold/hot physical risk nonincrease for each room across native return and measured uncertainty corners/tank saturation/comfort crossings. These are conservative command/model checks, not a claim that actual measured comfort cannot worsen; measured whole-trajectory acceptance is separate. Native emergency and forecast fallback are not replaced. In a storage-gap/fault context V73 abstains and leaves V71 exact action transaction alone. Every final selected actor's parameters stay immutable and hash-checked even if V71 performs speculative actor rollback. Prior command features use actual final emitted float32/int32 actions after V71 transaction, never speculative or post-hoc corrected commands.

## Actual training, not hand-coded control weights

`v73_train.py` uses mirrored **Evolution Strategies policy search**: sample Gaussian parameter directions, evaluate mirrored policies on matched actual closed-loop simulator episodes with identical scenario, initial state, public weather and occupancy/convection/process seeds. Original simulator weighted energy cost, carbon, discomfort and actual occupied-room tail statistics are the learning outcomes. Nested safety-first lexicographic ranks prioritize no new storage failure, no higher actual discomfort/tails, smaller worst positive per-room excursion, joint energy/carbon, then actual equal-case mean competition loss and worst room. Centered tied ranks over mirrored trials estimate a parameter-space gradient, with RMS learning step bounded in parameter space. It is an episodic reward-driven reinforcement-learning policy search, not supervised imitation or an analytical `_rollout_score` fit. There is no runtime reward access or online fitting against evaluation labels.

First two rounds train 138 output-head parameters, last two train all 588 shared-network parameters. Models start with deterministic random encoders and zero heads. Four fixed FIT batches from six ordinary + two varied occupancy transfer official-procedure generated scenarios (Fairbanks, Phoenix), two scenarios per batch, 432 five-minute decisions per trajectory (36 h through next actual opening); 2 mirrored directions = 4 candidate policies + matched V71 controls, 10 trajectories per round. After actual FIT signal, two checkpoints maximum (final ES center and safety-ranked best trial of the fourth round) are frozen for one common 8-case 1152-tick (96 h) paired FIT comparison covering delayed opening and subsequent rebound. No dates, cases, weights, comfort scoring tolerance, or candidate families retuned from a CAL/acceptance observation. Separate Singapore CAL layouts and new Atlanta full evaluation role are excluded from FIT; true heldout results require explicit separate release/freeze. Public climate families are reused from earlier project history, new generated geometry/weather strip pairing is not the Kaggle hidden test. Exact role configurations and source hashes are in physics' preregistered fold manifest. No V72 acceptance strip or labels in this training.

Actual E/C/D means and raw kWh are distinct. All metrics measured by native evaluator, one reward hook per actual interval, exact occupancy hash and t+2 label alignment, all room cold/hot counts, worst per-room/full/first-hour opening temperatures, degree/person-degree-minutes, explicit opening exposures and storage guard/inventory receipts. Model eligibility does not use evaluator's private labels. Every paired training receipt must match root-approved source/role/lock/checkpoint IDs. No relaxation of physical temperature comparisons/tolerance. Eligibility and model activation counters separate from actual changed gateway decisions on paired trajectories. A proposed resource interpolation is counted as a proposal, not an actual applied action; a selected finite-menu preference is reported separately from newly proposed interpolation selection.

## Pure and actual smoke verification

- 9 model tests (architecture dimensions, bounded output, variable geometry, room/AHU permutation equivariance, projection/vacancy identity, checkpoint integrity and external eligibility mask), 5 real organizer-gateway fixture tests (transport mocked; no simulator), 5 optimizer arithmetic tests, and 8 pure evaluator/provenance checks passed (27 total). Fixture nonzero inputs are technical excitations, not training results.
- Actual isolated fixed `v73-smoke` 144 steps: zero-head V73 and V71 exact gateway action, native reward, per-room/actual occupancy, storage and inventory parity, all 144 selected actor hashes immutable. One fixed untrained technical excitation altered 118/144 actual commands, 427 changed target-room opportunities; 113 resource proposal rows, *zero* eligible resource alternatives or resource selections. It increased weighted loss 0.763% (energy +1.187%, carbon +1.261%, discomfort −85.74%). This demonstrates integrated action change, not model improvement. Exact smoke code/lock and receipts preserved separately; smoke is not part of FIT or CAL.

## Actual result: stop, no performance claim

**The 10% goal was not reached.** This is a research-only trained checkpoint, not a recommended replacement for V71/V68 or a Kaggle submission. Training ran the complete fixed budget: **64 matched/scored trajectories, 44,928 five-minute simulator decisions**, eight generated FIT geometries with Fairbanks/Phoenix weather and varied occupancy (including transfer). Forty short trajectories (4 rounds × 10 × 432) were followed by 24 common 96-hour FIT trajectories (3 arms × 8 × 1,152). Two single-thread simulator processes, approximately 13.4 minutes of elapsed fit compute in this environment, ~1,204 seconds summed worker episode time. No CAL run; no final evaluation run. Those roles remain unopened.

| Round | Parameters updated | Actual differing candidate decisions (summed) | Parameter-step RMS | Safety-ranked best trial |
|---|---:|---:|---:|---|
| 0 | 138 | 1,347 | .020 | d01-plus |
| 1 | 138 | 1,197 | .020 | d00-minus |
| 2 | 588 | 1,611 | .015 | d00-minus |
| 3 | 588 | 1,187 | .015 | d01-plus |

The short trials had a real learning signal but did not solve the safety/resource tradeoff. Round 0 d00-minus lowered short FIT loss **1.205%**, weighted E 0.649%, C 2.035%, D 0.673%, but failed strict occupied-room tails (17 failures). Round 1 safety-ranked d00-minus lowered D 84.29% with zero strict tail failures, but raised E 6.49%, C 1.43%, and loss 2.93%. These are different training batches, not independent generalization or a monotone learning curve. The nonzero actual rank utilities and all four exact parameter updates are independently recomputable from the included receipts.

### Common long FIT comparison (not held-out)

Equal weights per eight matched 96h cases; loss is E+C+D, all three are already weighted native score components. Raw kWh is electric+gas energy, not the weighted score.

| Measure | Native V71 | Final ES center | Selected V73 research checkpoint | Selected change |
|---|---:|---:|---:|---:|
| Weighted loss | .009339668664 | .009371008737 | .009347052143 | +0.079055% (worse) |
| Weighted energy cost (E) | .003138828449 | +0.543676% vs V71 | .003141509716 | +0.085423% |
| Weighted carbon (C) | .004783845509 | +1.015961% vs V71 | .004788828255 | +0.104158% |
| Weighted discomfort (D) | .001416994706 | −2.422522% vs V71 | .001416714172 | −0.019798% |
| Average raw total kWh | 616.742117 | +0.995833% vs V71 | 617.988480 | +0.202088% |
| Cases with higher actual D or occupied-room tails | — | 5 | 3 | failed |
| Strict per-room count/degree/worst-tail failures | — | 47 | 36 | failed |
| Worst positive per-room peak delta (K) | — | .0739440918 | .01171875 | failed |
| Differing gateway decisions | — | 2,632 | 1,195 | 3/8 cases changed |
| Added storage safety faults | — | 0 | 0 | pass |

The selected checkpoint is the actually evaluated best trial from round 3, not the final gradient center. Its exact weight SHA is `56dfc56630c4ac684500df3cebcae24ffcab4b4192eb067b86cfe86bbcbba9ec`; the final trained center remains in `checkpoints/trained-center.json` for comparison. Selection was frozen by safety-first training rank before any independent role. There were 123 resource-menu selections for the selected checkpoint, **only one** newly proposed interpolation actually chosen; the final center had 118 resource selections, also only one new interpolation. Most action changes came from the conservative learned thermal target heads. Five of eight selected-checkpoint cases were exact no-ops; it abstained 118 times during unsupported storage-gap conditions in tr04. No new storage faults is not a blanket comfort/safety guarantee.

Concrete failure cases: tr04 loss +6.20%, E +5.38%, C +6.94%; tr05 loss −0.875%, E −1.58%, C −0.354% but D +17.08%, opening hot count 1→3; tr-transfer02 loss −0.0259% but E/C slightly higher. Both long FIT checkpoints fail the preregistered gate for independent calibration (lower mean loss/E/C, actual actions on at least two cases, complete opening, no storage faults), and the stricter joint discomfort/per-room gate. The correct response is to stop, not tune on sealed data, not choose whichever short run looks best, and not weaken comfort tolerances. The notebook bundles the closest safety-ranked failed research checkpoint only to make the experiment inspectable.

**Acceptance conditions for future genuinely independent evidence:** exact paired 8,640-tick trajectories on entirely disjoint generated buildings/climate roles, equal-case mean loss at least 10% lower than paired incumbent, weighted E and C both lower, D not increased, no new occupied-room cold/hot peak/count/degree or next-opening tail regression and no new storage guard faults, with actual changed gateway actions. FIT and smoke do not qualify. Stop at failed FIT/CAL; no claims about public leaderboard or hidden-test score. V71 is the actual baseline for these paired experiments; a fresh comparison with V67/V68 would be required to assert the user's original goal.

## Files and reproducibility scope

- Standalone `../../submissions/submission-nb - Version 73.ipynb` embeds the selected trained-but-unqualified weights; SHA `ebd7fdd7d136274f1f0f67e5110d7e00f1ec5595bfd508aa67c1b71d6d022ba8`. `v73-template.ipynb` is the separately pinned zero-head template, not the selected checkpoint. The final notebook was independently rebuilt bit-for-bit and passed 40 synthetic organizer gateway API calls with exact baked-vs-injected nonzero weights/actions and immutable selected actor state. Those are technical fixture tests, not score evidence.
- `v73_model.py`, `v73_overlay.py`, `build_v73.py` implement the shared model, causal/physical adapter, and standalone notebook assembler; `v73_train.py`, `v73_continue_guard.py`, `v73_eval.py`, `v73_metrics.py` are actual closed-loop training/evaluation source. `v73_eval_smoke_pinned.py` preserves the earlier smoke evaluator prior to a provenance-only lock-verification change.
- `data/fit-assets.tar.gz` contains only the eight generated FIT geometry/configuration sets, exact synthetic occupancy source modules, seeds/times and path-aliased train-role metadata. Public Fairbanks/Phoenix weather files already in `competition_material/Data` are referenced by exact hash, not duplicated. No calibration/acceptance labels, raw heldout datasets or role files are distributed.
- `results/fit-receipts.tar.gz` contains all 64 actual FIT receipts, trial/updated checkpoints, four round freezes/ranks/updates, long-FIT comparison and termination state. `results/round*-round_result.json` and `results/long_fit_result.json` are readable per-case aggregates extracted from the same evidence. `results/smoke-receipts.tar.gz` preserves native/zero/excitation score receipts and locks.
- `locks/` historical immutable SHA pins; `results/portable-digest-map.json` maps original evidence hashes to the published files. Only machine-specific path strings were mechanically replaced with portable aliases where necessary, not score values, action hashes, actual labels, seeds, clock keys, counts or weights. Original historical lock references stay as originally recorded. In particular relocated metadata bytes have new hashes and are **not** represented as the original signed/approved role.
- `verify_training_evidence.py` recomputes every mirrored direction, every actual paired metric, each safety rank, all four ES updates and long-FIT checkpoint selection from the archived returns. The data-only verifier separately ran on the portable archive and matched all 64 records, 44,928 scored decisions, every exact trained parameter digest, with no simulator, no new data and no CAL/acceptance access.


## Reproduction

Use the compatible official simulator environment and exact parent/checkpoint/fold assets. `build_v73.py` prepends nothing to the original V71 controller cell: it retains exact V71 source as prefix, appends the independent model/actor extension, preserves the organizer's final server cell, and changes only notebook markdown title and appended code. A V73 notebook is standalone; external model files are needed only to rerun training or build with another exact checkpoint. A checkpoint pins parent, feature order, version, parameter count and SHA of canonical float64 weights. `python -m unittest -v test_v73_model.py test_v73_gateway.py test_v73_train.py test_v73_eval.py` runs pure tests when public adapter and parent paths are set; no fitting or actual simulator evaluation during these unit tests.

See the immutable FIT lock and protocol for explicit root-reviewed run constraints. `v73_train.py pilot` executes only the first fixed 4320-tick FIT pilot with two workers; `continue` or the stricter continuation guard repeats only the remaining predeclared FIT rounds and long comparison, after separate approval. Exact pinned generated role view, notebook, checkpoint, lock SHA and protocol SHA are required. No command in this documentation unlocks CAL or final acceptance automatically.


### Rebuild the notebook and replay the recorded training without simulation

From the repository's `Co_Kaggle/g8/rl/v73` directory in an appropriate Python 3.12 environment:

```bash
python build_v73.py --base '../../submissions/submission-nb - Version 71.ipynb' \
  --checkpoint checkpoints/selected.json --output rebuilt73.ipynb --receipt rebuilt73.json
python verify_training_evidence.py --receipts results/fit-receipts.tar.gz \
  --lock locks/fit-run-lock.json --protocol locks/fit-protocol.json \
  --zero-checkpoint checkpoints/zero.json --out replay-receipt.json
CO_AMAP_ROOT=../../../.. V73_PARENT='../../submissions/submission-nb - Version 71.ipynb' \
  V73_TEMPLATE=v73-template.ipynb python -m unittest -v \
  test_v73_model.py test_v73_gateway.py test_v73_train.py test_v73_eval.py
```

Check the output notebook SHA against the recorded standalone SHA. The replay verifies the historical numerical optimization exactly rather than recalculating counterfactual predictions as simulator truth. Tests need the public gateway adapter/runtime packages. The selected nonzero notebook is deliberately kept distinct from the injected zero-head fixture template.

### Recreate an actual FIT run in a different checkout (new separately reviewed experiment)

The historical training lock pins exact *absolute* scenario paths. For reproducibility without those paths, `prepare_fit_relocation.py` verifies every archived generated asset and repository weather hash, reconstructs the FIT-only paths/Gin configs, then creates isolated copies of the trainer/evaluator with **only the exact FIT view SHA and FIT lock literals** changed. It registers a new reviewed role/run lock and protocol with all other protocol fields identical. This metadata-only preparation was successfully tested; it does not launch a simulation. Historical files remain untouched.

```bash
python prepare_fit_relocation.py --repo ../../../.. \
  --parent '../../submissions/submission-nb - Version 71.ipynb' --out relocated-fit
```

In `relocated-fit`, inspect `relocation-receipt.json` and the new role and protocol, then review the exact SHA values and separately authorize the locked run. Run `python v73_train.py pilot --help` for the required literal arguments; use the freshly registered view/lock/protocol and exact V71/zero template/checkpoint, max two single-thread workers. Continue only on real signal using the finite preregistered continuation and no-role-expansion rules. Running the relocation script does not pre-approve any live work. Numeric replay of historical receipts is already verified; repeating the full simulator training after mechanical relocation was not undertaken, and independent calibration/final roles are deliberately absent.
