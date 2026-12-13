# Can an offline move selector learn which two expensive refits are worth running?

**No training run.** The indexed archive does not support a fair held-out test. It contains many trials, and even a few real improvements, but not two independent held-out lineages with at least five distinct, opportunity-bearing starting geometries each. A model fitted anyway could seem to succeed simply by recognizing one layout, one mechanism, or which endpoints were selected for expensive checking.

## Gate and counting rule
We required at least three independent source lineages overall. Each of at least two held-out lineages must supply five independent parent geometries where at least four different choices have verified full-count endpoints, and the best matched choice is at least **0.001 side units narrower than the direct refit**. Choose only two for a future shortlist. We even count the direct path among the four in the eligibility screen, a more permissive threshold than requiring four additional moves. A different perturbation of a parent is a different action, not an independent training parent. A run directory, optimizer arm, symmetry sector, or alternate transport is not a new source lineage.

For each eligible endpoint the label is the **worst** of the already-recorded v20 literal/round-trip/default widths, with all three accepted. The attainable benefit (“oracle headroom”) is direct width minus the smallest equally budgeted verified width from that same parent, including direct as a choice. Records of infeasible LPs, soft residuals, and bare numeric spans are not legal labels. An absent exact result is **unknown**, never a coded loss. A selectively polished finalist is not another independent move or an interchangeable raw-stage result. No geometries were reconstructed or rescored and no predictive features, target IDs, post-fit variables, or target poses were supplied to any model.

| Indexed cohort | What is actually available | Why it does not qualify |
|---|---|---|
| Historical S3/S5/easy calibration | 153 attempted refits from 17 source cases. 92 three-route widths; 49 attempts have no hard-LP endpoint, 12 have an explicit rejected/mixed set of routes. Eight cases have a verified direct result plus at least three same-budget jitter alternatives. | Only **one** of those eight clears 0.001: S3 n106, improvement 0.00150450950022. Reusing the six jitter variants as independent parents would multiply one example. Fixed/snap skip the nonlinear schedule and are not matched actions. |
| n51 rigid faults | 434 fully labelled paths, 62 cut contexts × 7 choices, one underlying donor. | Even counting every cut separately, best drop against no slip is **1.0e−15**; zero starts meet 0.001. |
| n132 graph walks | 96 legal visits; reconstructing parent identity and discarding repeated action labels gives 43 distinct parents: 40 have one outgoing action, two have two, one has 40. | Only the original parent branches ≥4 ways. Best proposal off it is wider than the unchanged incumbent; intermediate parents lack same-parent direct refits. A gain from an earlier uphill peak is not matched headroom. |
| n55 direct vs exchange | 259 matched starting IDs, two possible actions each. All 518 numeric LPs completed; exact **initial-stage** widths retained on 6 direct and 7 exchange rows (2 common IDs). **Polished-stage** widths retained on 12 rows per arm (4 common). Any-stage union: 16/15 IDs, not 259 verified counterfactual panels. | Two actions rather than four. Zero ≥0.001 exchange wins among the matched exact IDs at either individual stage. Other rows have no retained exact label at that stage; this is not evidence that they failed. |
| n29 post-hoc exchange | 135 intervention specifications per arm, all descended from **one** input. The direct ablation measures 5.942732191161576 versus 5.934342039612902 for the best later descendant. | Real headroom on one geometry, but targeted/decoy schedules use previously seen target adjacency information; finalists are selectively polished and the last descendant has extra work. Not an independent holdout or an equal-budget win. |

The receipt additionally lists bounded documentation screens of two- and three-arm cold experiments, one-source continuations, partial/infeasible refits and construction controls. These cannot be pasted together across differing seeds, compute schedules or mechanisms to create four matched actions. **There are many donor lineages in the archive; zero qualifying held-out lineages were demonstrated by this particular inventory**, not zero source lineages overall. The selection rule was not relaxed.

## What was saved
- `inventory.py`: two standard-library-only operations. `extract` reads an explicit finite list of canonical receipts/method indexes; `audit` computes the reported results from stripped metadata. Only source identifiers, action groupings, comparator settings, declared outcome status and verified widths enter the gate.
- `evidence.json.gz`: compact extracted evidence, including SHA-256 references for the 32 canonical files. It contains no square positions, target contact graphs, optimizer residuals, gradient traces or model feature vectors.
- `receipt.json`: per-cohort statuses, exact per-parent calibration comparisons, both n55/n29 verification stages and final stop decision. The n29 two-arm stage contrasts are targeted vs decoy, not direct vs exchange.
- `replay.sh`: independently recalculates the gate without extracting the original raw logs. Optional `--from-source` re-extracts the canonical indexes under the local g9-temp8 project root and verifies the stripped evidence.

Run from g9-temp8:

    sh research_astra_solver/shortlist_archive/replay.sh
    sh research_astra_solver/shortlist_archive/replay.sh --from-source

No ranker/heuristic selection, baseline fitting, geometry optimization, new metric calls, score offer or remote action was performed. A future valid dataset would log the same complete set of moves per independent parent at fixed budgets, both accepted and rejected outcomes, and a frozen prefit feature snapshot before any endpoint selection. This is a logging design, not an experiment started here.
