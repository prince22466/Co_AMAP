# Signed full-vertex nonlinear branch polish

**No score offer.** This is a polishing test on previously certified poses, not a new from-scratch search.

For each pair choose one directed square support normal and separately constrain all four vertices of its neighbor to stay outside that support line. This gives smooth constraints even when neighboring edges are parallel. Wall constraints similarly act on individual vertices. Minimize box side with analytic SLSQP Jacobians. Compare the original signed branches with up to 24 plausible single changes and 12 paired changes that share a tile. At most 0.32 units of center movement per coordinate per trial; excludes neither untested sign choices nor general geometries.

Positive control: for three touching squares starting in a row, the fixed-order solver returned side 3. Changing the second separator to a vertical one produces a verified side 2. Analytic gradients agree with a directional finite difference. All 95 scored results passed four routes: exact source, Python float, pandas default-and-save, and pandas round-trip-and-save.

* Independent n18 witness from the sealed pressure experiment: **4.840348466446171 → 4.8228757628963965**, within **0.0000001074** of S13 but still worse. No incumbent n18 poses entered the optimizer. As a post-fit check, the sorted 153 center-pair distances differ from the incumbent by as much as 0.17159, ruling out a rigid-motion or relabeling duplicate. None of the tested branches beat the incumbent.
* Transfer to both first-party 3body_1 protected n29 finalists from PR #290: best **5.934341945328243**, still **0.00050848** worse than the pinned S13 n29 side 5.9338334626769332. Negligible improvement of numerical clearance only. Donors are held byte-for-byte, sourced from commit `7f780b8b632224166b6f2a4f115b9bc550eb8ea6`, under `temp8/3body_1/cavity/exchange29`.

Replay from `Co_Kaggle/g9`:
```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
D=autoresearch/temp8/dotty_1/contact_branches
python -m autoresearch.temp8.dotty_1.contact_branches.branches "$D/donors/n18_blind.csv" branches_n18_run
python -m autoresearch.temp8.dotty_1.contact_branches.branches "$D/donors/contract_best_0.csv" branches_n29_0_run --reference 5.9338334626769332
python -m autoresearch.temp8.dotty_1.contact_branches.branches "$D/donors/contract_best_1.csv" branches_n29_1_run --reference 5.9338334626769332
```
