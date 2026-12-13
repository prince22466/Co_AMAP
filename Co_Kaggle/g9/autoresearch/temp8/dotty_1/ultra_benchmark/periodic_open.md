# Fractional torus-to-open continuation calibration

**Calibration only; neither pipeline passed the strict blind gate, so no scale.** No production target or reference coordinates. The blind n10 target is **3.70825**. The planted n5 cut demonstration provides mechanism evidence, not a blind target result.

## Primary preregistered comparison

Use fractional center offsets and angles in a stretched/sheared periodic cell. Neighbor-image overlap uses the exact convex polygon clipping and analytic flux derivatives from the earlier calibration. Optimize a torus at two cell sizes, then propose two cyclic-origin cuts. Simultaneously remove shear and stretch and phase out the periodic neighbors as open-square boundary constraints enter. The matched direct-open pipeline never turns on wrapping and gets one uncut direct continuation plus one ranked cyclic chart. The two pipelines share initial geometries, cell sizes, two proposal slots and objective evaluation caps (230 / 320 prephase, 330 / 430 / 590 per post-cut branch). **The primary comparison is pipeline versus pipeline, not the isolated effect of periodic weights or chart choice.**

The n5 planted control hid a known mixed-bearing arrangement under 16 arbitrary cyclic shifts. Correcting only the cut (no pose fitting) recovered a side below **2.7099** in **16/16**, versus **1/16** at the wrapped origin. The saved wrapped example is **3.0634531345**; cutting recovers **2.7071072933**. Periodic energy changes <**5.56e-17** under integer shifts of individual offsets, and its directional derivative agrees with finite differences to **1.07e-9**.

| Blind n10 | Periodic pipeline | Direct-open pipeline |
|---|---:|---:|
| Best exact side | 3.710783871659968 | **3.708872593252646** |
| Median best of two per matched start | **3.7703505078** | 4.0006210455 |
| Strict gate passes | 0/32 | 0/32 |

Periodic won **24/32** paired sides (over 1e-8), but missed the best direct result and the strict gate. All 128 branch finalists passed direct decimal, pandas float round-trip, and pandas default-resave routes of pinned Kaggle v20. No transfer or incumbent refinement.

## Independent frozen-cut diagnostic

Transform each tile's four corners by the inverse of the actual skew-cell basis. Enumerate the finite arrangements between projected fractional endpoints, then minimize the union of x/y crossing masks. A separate direct vertex test verifies the chosen mask. This finds the minimum number of pierced tiles for those frozen offsets under a fractional projection guard; it is not a packing-wide or post-motion bound. Median minimum pierced was **3** periodic / **2** direct. Joint cut search helps versus independently picked axes in **15/32** periodic states and **4/32** direct states. The heuristic chart selection used by the primary pipeline pierces, in median, two more tiles than this discrete optimum in both arms. This audit does not change primary chart selection or rerun open fits.

## Secondary crossed check (separate output)

Replay the same prestate for both arms. Both now choose two ranked cyclic charts and use zero wrapping after the cut. This isolates the prefit choice from the difference in downstream chart slots and late wrapping. All 128 secondary branches passed the same three parser routes. Periodic prefit won **19/32** match-ups; medians **3.82293462** vs **3.97408168**, best **3.70983248458** vs **3.70887259325**. No strict gate pass. With the same periodic prestate and cuts, adding late wrap wins **19/32** over removing it (better median, worse best). For the open prefit, replacing uncut+ranked with two ranked cuts helps **16**, hurts **4**, ties **12**. These are calibration diagnostics, not a scale result.

## Replay

From repository `Co_Kaggle/g9`:
```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
D=autoresearch.temp8.dotty_1.ultra_benchmark
python -Wignore -m "$D.periodic_open" periodic_open
python -Wignore -m "$D.periodic_frozen_audit" periodic_open
python -Wignore -m "$D.periodic_cross" periodic_open periodic_cross
```

Source: `periodic_open.cpp`, `periodic_open.py`, `periodic_frozen_audit.py`, `periodic_cross.py`; shared `polygon_flux` module/source. A clean separate primary replay took **7.027 s wall / 12.613 s user / 0.486 s sys** and matched the primary receipt and all four CSVs byte-for-byte. Primary `periodic_open/receipt.json` SHA-256 `6f53c91d82aaf2991f25960c58bbd280f11ff9ee68284ae3144a2d659ed1c898`; skew audit `35e6e333ba054a6b87a830c4dc6bfa7edb43ab4f5e1f2f367387e0516686d2c9`; secondary receipt `00329749c64ad64479af2fada7f6ad70cfa2600c720d21e700aa0bdd81730948`. All saved representatives independently verified through **four paths** (original decimal, Python float repr, pandas round-trip, pandas default). No binary needed for artifact release. No external coordinates or Kaggle action.

The full primary and crossed receipts are stored as `receipt.json.gz`. Compare the decompressed bytes with fresh outputs. The independent orthogonal cut implementation and exact planted audit are in `dotty_1/cut_audit`.
