# Blind 54→55 transfer: both arms formed an eight-square bottom row

**The gate was 7.9511939068; neither arm reached it.** Of 259 identical starting layouts per arm, the best legal direct fit measured **8.000001190001294** and the best geometry-based contact exchange measured **8.000001190001846** (worst of three pinned v20 routes). The 0.00000119 excess over 8 is principally solver clearance, not meaningful packing gain. The missing 0.04880728 to the gate is real. No S13 improvement, aggregate change, or submission is claimed.

### A specific bottleneck visible without the answer

In both best CSVs the newcomer, ID 54, joined seven nearly perfectly axial squares along the bottom: IDs **18, 54, 32, 31, 30, 29, 28, 27**. Their x coordinates run from 0.5 to 7.50000119 at spacings of approximately 1.00000017. Their y coordinates agree within 3.3×10⁻¹³ and their bearings differ from axial by less than 8×10⁻¹³ rad. The row alone spans the full width. Compressing the surrounding tilted squares cannot make *these two layouts* narrower than that row; this is not an impossibility proof for other n55 layouts.

The exchange did make substantial moves. After allowing D4 symmetry and a new closest-center Hungarian matching of 54 donors to any 54 finalists, 38 donor centers moved at least 0.1 unit and 12 bearings changed by at least 2°. Relative to the 54-square donor this retained subset lost 27 and gained 10 physical near contacts (signed SAT clearance <0.015). But none of the four new contacts requested in the winning case survived final polishing. Earliest legal LP results: exchange won 136, direct won 122, 1 tied within 10⁻⁶; median exchange improvement 0.00000897. Neither won at the recovery criterion. This does not transfer the earlier n29 post-hoc success.

### Inputs, controls, and stopping

* The immutable plan was written *before running augmentation or search*: `plan.json`, SHA-256 `33b320306f5434ffd71d79988ddf97802b21c4b35fbb4a3099310b268bcec677`. It fixed the seed counts/selection, score threshold, two arms, budgets, verification and stop. A NumPy-integer-to-JSON serialization error prevented the first seed manifest from being saved; it was corrected before the first optimizer evaluation, without changing settings, seeds, or outcomes.
* `donor54.py` stops physically after reading n54 square_id 53; only the 54-row donor (side 7.846667192843496) and its coordinate convention were used. No n55 positions, adjacency, description, or target-layout statistics were accessed, before or after sealing. The original source SHA in `seeds.json` is of the header and the 54 donor rows, not a bulk file parse.
* From 6,000 candidate donor-inspired opposite staircases, 4,610 passed the compatible-bank/count screen. 195 starts were selected by geometric penalty and prespecified strata; 64 further starts added a full-size entrant to a perturbed donor. Both arms received exactly the same 259 arrays. This includes all 55 full-sized tiles; intermediate optimization may have overlaps, not reduced tile sizes.
* The exchange arm encouraged four old physical contacts to open and four local noncontacts to close, without a reference graph. The direct arm had identical box schedules, nonlinear losses/caps, and starts, with only those springs disabled. Both released the springs for final descent and used identical center LP and free-bearing SLSQP polishing of their best 12 distinct starts, followed by pinned v20 validation. Total first-stage optimizer evaluations were 236,177 direct and 236,614 exchange.
* All 518 hard-center fits completed; accepted endpoint bytes are separately checked via direct decimal CSV, pandas round-trip, and pandas default routes. The two canonical finalist group hashes are `ad68eefae49caff45de2dcac182e6d8dd133ab5e7e4d1ffbd6f2c733f052301e` (direct) and `bb33e763ea3f1f6536f4d00f340214f2430e8d70b93d2f75474c4577b8a86168` (exchange).
* Stop as preregistered; no further n55 starts after this result. The row audit is a read-only measurement on the two sealed finalists.

### Reproduce

From the G9 scratch/export root containing `local_replay`, `seam` and the S13 source:

```sh
sh research_astra_solver/recover55/run.sh s13.csv research_astra_solver/recover55/replay local_replay
```

`plan.json` is the frozen design. `seeds.json` / `specs.json` identify the matched starts; `rows_{0,1}.json.gz` / `arm_{0,1}.json` retain the solver outcomes; `best_{0,1}.csv` / `checks.json` are the metric outputs. `seal.json` hashes source, design and raw output receipts; regenerated time-containing receipts can have different hashes even when the pose bytes match. `row55.py` and `wall_row.json` independently describe the flat row on the sealed output only. Native binaries and generated starts are not needed for distribution.

Independent replay matched the sealed checks and wall-row geometry byte-for-byte, without opening any n=55 reference poses.
