# Collect paired V68 training labels

This is an offline CPU harness, **not** submitted controller code. The pinned V68 notebook generates its original candidates and performs its original feasibility/comfort checks. At a normal AHU decision, we compare its selected action with one other existing candidate. No private simulator feature is passed into a live decision.

## Reproduce the prospective panel

Use the repository's shipped Smart Buildings simulator/data and a Linux or WSL2 Python 3.12 environment. The organizer dependency pins are in `Co_Kaggle/g8/rl/p0/requirements-simulator.txt` (not the additional Torch requirements in `rl/common`). Use the collector from its directory:

```bash
ROOT="$(git rev-parse --show-toplevel)"
python -m pip install -r "$ROOT/Co_Kaggle/g8/rl/p0/requirements-simulator.txt"
python run_panel.py --repo "$ROOT" --out ./reproduced-panel
```

The output path must not already exist. CPU math runs with single-thread settings. Allow several minutes per case. The collector uses POSIX fork and Numba 0.60's RNG internals; it is not intended for Windows native execution or for loading into a multithreaded production service. Pin the simulator files as well as the notebook to the code/data used here (repo base `dcde8b1401ed4f2089d5afff256dc84ca5e40df3`). It fails if the V68 notebook hash differs.

For a separate diagnostic case, use `python collect.py --help`; set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1` before launch. The output contains `pairs.jsonl` for the trainer and `receipt.json` for auditing. To compare outcomes between branches exactly, compare unrounded floats; do not aggregate overlapping windows as additional episode savings.

## How collection works

1. Reset the plant to the explicitly supplied timestamp. Only the diagnostic Gin start date and occupancy/convection seeds change. Confirm the effective reset clock. A pristine V68 instance must emit exactly the same commands as the instrumented parent on every timestep.
2. Take the first eligible **pure-cooling** decisions, at least eight ticks apart. Only consider finite, distinct existing SAT alternatives outside an emergency or forecast-risk override. Alternate colder/warmer requests where possible, select nearest SAT difference, and break ties with V68 cost then candidate index. This samples one alternative, **not all actions**. The first sampled decision is not necessarily the first occupied tick. The incumbent is **V68's actual chosen index**, not necessarily its P10 reference. To measure a rejected but physically feasible alternative, the one offline intervention deliberately overrides the *ranking* outcome after the minimum-gain comparison. It does not disable hard feasibility or emergency checks; no deployable selector is installed.
3. Before dispatching the chosen action, fork twice. Restore the Python, NumPy and Numba RNG states in both children. One uses the original index, the other the alternative. Other AHUs retain normal dispatch, including on the intervention tick; both branches use ordinary V68 thereafter. Gateway shape, type, range and binary constraints remain in force. Discard changed branches that produced an identical first gateway command.
4. Capture rewards from the actual step, never a second plant query. Inspect true room occupancy/temperatures and meter data **only after acting**, for labels and auditing. Reject a case if the entire no-change trajectory (including actions, observations, occupancy hashes, weighted costs and meter readings) differs from its unbranched parent. Reject any alternative with a different timestamp or occupancy path.
5. The training targets are (challenger − incumbent) weighted energy cost, carbon and discomfort, divided by incumbent **total** weighted loss for the same window. No label, future observation, true occupancy or meter is an inference feature. The raw electric and gas kWh columns are **not** weighted score contributions. Receipts store the absolute values/deltas and cold/hot occupied room-step counts for both branches.
6. Measure 10 and 48 ticks (50 min / 4 h); separately measure through the common fixed end time. The long label is exported only if a later calendar day's observed positive occupancy follows at least 12 consecutive vacant 5-minute ticks, with at least 12 ticks of follow-through including the opening. `opening_tick` is a zero-based offset from the intervention, `opening_n_steps` is the total number of outcome ticks to the fixed end, and `adv_opening` uses that entire window. A missing opening is **not** zero loss. This deliberately does not pretend a weekend without occupancy is a recovery test.

## Splits and limitations

`pilot_panel.tsv` fixes five local scenario-days, before examining their outputs. All start at 08:00 simulation time, intervene only in the first 80 steps and stop all arms after 312 decisions. The simulator offsets the logged reward interval by one step: the receipts, not an assumed wall-clock formula, give the actual end timestamps (10:05 the next day on this panel). The maximal first-action quotas are 5, 5, 3, 3, 3. Training cases share neither building nor weather city with the **unseen-both** cohort. The separate known-layout/unseen-city and unseen-layout/known-city cohorts distinguish two different kinds of transfer. The full scenario identifier is a layout and local weather **strip**; two different strip IDs can represent the same city. No random row split or tuning on held-out labels.

This pilot is additional to the 64 archived cooling pairs. It is not a bit-for-bit reconstruction of that older dataset: the dates, endpoints and quotas differ; this implementation captures native rewards without an extra call. Diagnose the two cohorts separately. The short and next-opening sums are labels for a **single intervention** followed by V68, not the result of repeatedly applying a learned policy. Equal 30-day paired episodes and comfort/energy/carbon checks still matter. The panel covers no heating, unoccupied recovery or emergency alternatives.

`python -m unittest discover -s . -p test_collector.py` runs the fast collector checks (NumPy only). Simulator run receipts, not those unit tests, establish the paired-action evidence.
