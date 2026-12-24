# V71 locked independent full diagnostic — Denver2, layout4, Jan15 2023
**Diagnostic, not promotion.** Both candidates failed strict per-room no-regression
on exposed Denver5. Frozen contextual candidate cc602 has an additional independent
code review finding (symmetric reserve uses maximum rather than minimum directional
slack). E119 is the experimental V71 development parent, not an accepted
controller. No change or model selection inside this independent panel.

Original stock case building_train_4/denver_2 starts February26; that exogenous
strip overlaps a protected V72 acceptance sequence and is excluded. Selected
stock-derived start January15 06:00 through February14 06:00, exactly 8640
five-minute steps. Exact case/dated run not in enumerated prior V70 experiments;
geometry/weather station identities reused elsewhere, so don't claim unseen
building identity or all prior project history proven unseen. Patched config
diff is one start_timestamp line only. Preserves native stock occupancy constructor
seed17321, convection5, process NumPy/Python701613, actual recorded weather
720 hourly records, no synthetic future-observation feature.

Before any outcome was read, lock.json pins exact 3 notebooks, patched config,
proposal, all original input hashes, simulator python tree, runner/physical
capture/terminal code, package versions, criterion and execution arm order.
Lock SHA256 2241f20f6dd456b7a66e53f9129f4261e1fdecdd49468d09a2d7e050f10a5f5e.
No early stopping, retuning, partial-score selection or changing acceptance.

## Reproduce

Install locked environment (see lock.json; package version differences with
organizer image are acknowledged). From any shell, use absolute paths. Let
this directory be RUN_DIR and checkout Co_AMAP root REPO, and place exact
e119 and cc602 notebooks where indicated.

    export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MPLBACKEND=Agg
    python "$RUN_DIR/run.py" --repo "$REPO" --case building_train_4/denver_2 --phase independent --version 68 --notebook "$REPO/Co_Kaggle/g8/submissions/submission-nb - Version 68.ipynb" --steps 8640 --arm v68 --lock "$RUN_DIR/lock.json" --out "$RUN_DIR/v68"
    python "$RUN_DIR/run.py" --repo "$REPO" --case building_train_4/denver_2 --phase independent --version 71 --notebook "$E119_NOTEBOOK" --steps 8640 --arm e119 --lock "$RUN_DIR/lock.json" --out "$RUN_DIR/e119"
    python "$RUN_DIR/run.py" --repo "$REPO" --case building_train_4/denver_2 --phase independent --version 71 --notebook "$CC602_NOTEBOOK" --steps 8640 --arm cc602 --lock "$RUN_DIR/lock.json" --out "$RUN_DIR/cc602"
    python "$RUN_DIR/compare.py"

All output directories must be initially absent; no in-place overwrite.
Independent model-specific files are exact content-addressed artifacts.
The runner refuses mismatched source, stock inputs, start change, environment,
candidate, horizon and lock. Reproduction requires the matching stock competition
data and simulator tree. Terminal capture accesses solved arrays/plant stored
state, not mutable boiler sensor getter. Physical audit wraps existing native
thermal meter to capture actual weather, return and total flow without re-reading
mutable sensor, records actual pre/post tank and real delivered coil service.
The true-heating proxy is max(0, signed coil heat + shell dissipation at mean
measured water T + actual sensible inventory delta) every 300s. Official
meter/cost/carbon separately preserved. Comparing closed-loop delivered room
heat to another policy is not a same-state causal coil-effect experiment;
represented local service bounds are model/support conditional.

compare.py compares only all three complete pairs, verifies exact occupancy/time
hash and input hashes, disaggregated E/C/D, raw kWh, physically-accounted heat,
full and opening per-room counts and extrema, terminal stored tank/building/slab
inventory and terminal rooms, and actual flow-balance/native-target checks.
It records failures at full precision including one ULP differences. Even
independent diagnostic success cannot erase exposed failures or certify the
rejected contextual code. The comparison never promotes a controller.
