# V73 experiment B: bidirectional occupied comfort margins (rejected)

**Research evidence only. Keep the original V73 notebook and V71 parent unchanged.** This is an additive continuation after the first actual V73 FIT experiment failed. No calibration or final independent data accessed. Neither the technical excitation nor trained center is recommended for submission. The 10% goal remains unmet.

> **Publication scope:** This PR carries source, weights, protocol, aggregate FIT/smoke results, diagnosis and verification receipts only. The two row-level episode archives were independently verified and retained locally, but are **not uploaded due to unavailable publication permission**. Their exact sizes and SHA-256 digests are recorded in [archive status](ARCHIVE_STATUS.json). No raw trace/room-label payload is included.

## What was trained

We changed the learned occupied target head projection, not occupancy/recovery/emergency or tank management. The model learns signed relief/tightening only inside the existing native inward comfort margin (no arbitrary extra setback). Relief retains the inherited max(sigma,.02 K) uncertainty proxy, requires native stable and measured/pending forecast robust in true band, rejects any change in native .06 AHU demand-skip status, maintains native resource eligibility and actual V71 storage transaction. Bounds are safety constraints, not hand-written action choices. No learned resource-head action or early-recovery override. The fixed shared neural network previously used 588 trainable parameters; here only four latent room-output-head coefficients are searched (two per output, bias + random context feature projection), without changing encoders or any resource head.

The learning objective is actual equal-case score delta, continuous augmented-Lagrangian penalties for measured signed E/C, worst per-case D, exact room/opening peaks, exposure-weighted adverse counts and degree/person-degree severity, and a paired mean+SE heuristic. Empirical scales come from previous exposed FIT baseline trajectories, not an operational comfort bound. Existing exact per-room occupied tail safety is strengthened prospectively with **each opening×room**. No acceptance tolerances changed. See PREREG.md and locks/pilot-protocol.json.

## Actual isolated technical integration (not trained)

4-day training was preceded by three actual 144-step isolated smoke trajectories. V71 and V73 zero-head exact action, reward, occupancy, every room/opening field, all final action/temperature/airflow/occupancy trace arrays, storage transaction and terminal inventory parity. One explicitly frozen, untrained relief-only bias [−1,+1] excitation (resource heads zero) changed 107/144 actual lawful gateway actions, 326 admitted/528 requested room opportunities, 198 uncertainty vetoes and one AHU demand-skip veto. E −0.01835%, C −0.01836%, D −0.3496%, loss −0.02019%; no new measured tails/storage faults. The 12h smoke does not contain a complete actual reopening and is not training, generalization, nor performance acceptance. 38 technical/pure/gateway tests passed, including original exact zero identity and strengthened each-opening×room safety.

## Actual four-day FIT pilot

Fixed four generated FIT scenarios and identical public weather/occupancy/convection/initial conditions: tr01 and tr04 Fairbanks-family, tr02 and tr-transfer02 Phoenix-family (latter transfer). Four fresh native controls plus six antithetic room-only latent policies under three orthogonal mirrored directions. **28 complete 1,152-tick episodes, 32,256 actual scored legal gateway commands**, 426.3s elapsed, three workers at most, minimum available memory 3.65 GiB, no new V71 storage faults, no unsafe resource abort. All four repeated native anchors matched earlier native FIT exact action/reward/occupancy hashes, weighted terms, per-room/actual opening tails and terminal inventory/guard state despite new trace-enabled lock.

Equal-case mean native loss .00974488515711742 (E .0034090274798227243, C .004062275120140047, D .002273582557154649). Pilot trials:

| Trial | Actual loss Δ | E Δ | C Δ | D Δ | Actual changed decisions | New strict tail failures |
|---|---:|---:|---:|---:|---:|---:|
| d00-plus (best continuous return) | −.008496% | +.088929% | +.037872% | −.237423% | 1,975 | 45 |
| d00-minus | +.258428% | +.173533% | +.413109% | +.109346% | 2,113 | 64 |
| d01-plus | +.397759% | +.343090% | +.645135% | +.037736% | 2,002 | 70 |
| d01-minus | +.217563% | +.245725% | +.443738% | −.228776% | 1,977 | 63 |
| d02-plus | +.220814% | +.316328% | +.447502% | −.327430% | 2,112 | 78 |
| d02-minus | +.038086% | −.023960% | +.058667% | +.094346% | 2,048 | 114 |

Best actual continuous objective d00-plus .000616550025, measured loss .009744057221879805, raw −.040585%, worst positive room-peak delta .00592041015625 K. It does **not** jointly reduce energy and carbon nor pass exact comfort safety. All six policy trials failed the aggregate E+C+loss continuation gate and strict tail gate. No further fitting/simulation attempted under this protocol. The unscored updated center (cc34ea5de247de847b3f10e4976861d82301b532783f418a3f2d7fdb755b79d7) computes a genuine nonzero mirrored actual-return gradient and RMS-bounded latent update .11666666666666665, but **has not been evaluated**, so there is no measured center score, no accepted checkpoint and no new submission notebook.

All 24 candidate trajectories: 12,227 changed actual gateway actions, 33,478 admitted/69,803 requested relief roomticks, 36,278 uncertainty vetoes, low+high relief summed 239.453667 K-roomticks, 69,532 tightening rooms with total magnitude760.350256 K-roomticks, 34 AHU dispatch-skip vetoes, 116 storage-gap abstentions. No resource/recovery changes. A room can have relief and tightening on different bounds, so counts may overlap; magnitude is summed across all actual eligible bounds/ticks, not a physical temperature change.

## Concrete diagnosis, do not continue blind global target perturbation

- Out of 24 trial×case trajectories, 8 had lower total loss, 9 had both E/C lower, 3 had both E/C and loss lower (all cold tr01). **0** had E/C and loss lower without raising D, **0** passed all strict tails; 10 had no measured opening-tail regression, none added >5 K extreme count. Thus no positive joint safe label for a context selector from these global changes.
- tr01: three relief-heavy policies saved about .03–.06% total and E/C, but weighted discomfort increased and each had 13 strict room-tail regressions. None are suitable safe positive labels.
- Phoenix tr02: resource savings in favorable arms were ≤.006%, weighted D increased, and opening-specific tails failed. In transfer02 the largest loss reduction (−.450%) was comfort-driven with E +.161%, C +.124%. Pure margin changes offer very little resource headroom in these trajectories.
- Mild tr04 shows nonlinear plant effects: 5/6 candidates made total loss 1.59–13.11% worse, primarily E/C after the first recorded opening, despite modest in-band target changes, with raw gas boiler +4.22 to +22.04 kWh vs native120.634 kWh. Best d00-plus saved gas4.51 kWh but electric rose.798 kWh, weighted E +.466%, C −2.944%, despite D reduction and opening safety. Native storage-modified118 ticks retained only .00170 kWh once inventory proxy; one candidate retained nearly the same yet used +22.04 kWh gas. Losing the tiny hold is not a causal explanation for the large differences. All constrained guards remained legal. Paired trajectories have different endogenous histories after the first action change; phase differences identify rebound/coupling, not isolated single-action attribution.

The next worthwhile behavior experiment is **matched-state contextual candidate-outcome data collection** with exact V71 continuation through the next occupied opening, one resource-only intervention within the already admissible native menu, no global margin or tank changes. Do not fit a selector absent meaningful safe positive actual matched-state examples across layouts/climates. This addendum does not launch that experiment or claim a solution.

## Reproduce evidence and implementation

Original parent V71 exact e119 SHA, new **research zero-head template** v73-template.ipynb SHA 4792264f12d754aa1f069bfd809f1f68d60fc4e25ef47288925a8bd5c7f34a91, distinct from production V73. Historical locks/pilot-lock.json and pilot-protocol.json pin exact role/input/source bytes. FIT-only generated configs/weather hashes/assets are in the original V73 ../../data/fit-assets.tar.gz package. No need to copy data twice. No CAL/final manifests or data distributed.

The verified locally retained FIT archive (`results/fit-receipts.tar.gz`, not uploaded) includes all 28 real episodes and their compressed action/weighted-term/room-label traces, preaction trial freeze, weights, continuous objective/gradient and unscored center checkpoint, exact native parity and case diagnosis. The locally retained technical smoke archive (also not uploaded) includes all 3 real smoke receipts/traces and frozen technical locks. Aggregate results, weights, frozen source, and verification receipts are published directly; original record digests and path-only portable aliases are mapped separately in `results/portable-digest-map.json`. Machine-specific absolute path strings in metadata have been aliased without changing any score, labels, timestamp, action bytes, weights or historical approval digest. Historical lock source and parameter bytes are unchanged. Re-register any relocated paths in isolated copies, do not substitute a different role, scoring data or safety logic.

Replaying the **already measured** numerical learning is data-only, no new simulator or heldout labels. This command requires separate authorized access to the exact original locally retained FIT archive (SHA-256 in ARCHIVE_STATUS.json); it cannot be run using the published text-only PR alone:

    mkdir fit-replay
    tar -xzf results/fit-receipts.tar.gz -C fit-replay
    python verify_bidir_pilot.py --run fit-replay --lock locks/pilot-lock.json \
      --protocol locks/pilot-protocol.json --zero zero.json --out replay-verification.json

This independently rechecks exact actual command digest/legality, native score components from real trace rows, paired action counts, all strict room/opening metrics and the six objective/gradient/updated-center parameter digests. The replay has been successfully executed on the actual records and portable archive. A future replay of physical simulator runs requires exact authorized organizer data/dependencies, mechanical path-only role lock re-registration, and separately reviewed approval. No command/data in this addendum exposes independent heldouts.

Rebuild the zero-head and optionally the unscored research center with the same exact V71 parent using this directory's build_v73.py plus v73_model.py and v73_overlay.py; output is a research notebook, not a recommended replacement. Technical tests use the exact zero template, not unscored center. No production root notebook changed.
