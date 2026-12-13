# Blind n26 soft-to-rigid calibration at 10× budget

**All preregistered calibration gates pass. No S13 score gain or production fit.** The [primary shape-continuation paper](https://arxiv.org/html/2610.14463v1) reports an n26 recovery under a larger budget. Here 16 fresh random starts are paired across fixed-inradius rounded→hard, always-hard, and area-matched rigid growth. The program does not accept a packing dataset or target pose file, and did not open old n26 relay starts. Its only reference is the analytic side (7 + 3√2)/2.

Each run uses 25,000 initial, 75,000 path, and 15,000 fully hard settling steps, with all 325 exact shape pairs every step. All arms use the same pressure, noise, starts, and 598,000,000 pair evaluations. First-run native thread CPU seconds: 24.569 rounded, 25.087 hard, 26.961 area-growth (76.617 total, cap 130). All final results below are full nominal unit squares after true SAT legalization and at most three equal-budget hard-only tightenings per arm.

| Arm | Best true side before tightening | Best saved exact side | ≤5.6591883092 | ≤5.623 |
| --- | ---: | ---: | ---: | ---: |
| Rounded → hard | 5.6213266781 | 5.621320473412458 | 4/16 | 4/16 |
| Always hard | 5.7071100536 | 5.707106913612955 | 0/16 | 0/16 |
| Equal-area rigid growth | 5.7071104414 | 5.707106913612958 | 0/16 | 0/16 |

Rounded’s side edge is **0.0857864402** over the best matched control, but it is still about **1.30e-7 above the analytic reference**. All four rounded near-known outcomes clear the late contact-change and same-seed nearest-neighbor transition tests. None matches any control endpoint under container translation, D4 symmetries, and optimal square assignment. They remain four distinguishable physical representatives under the preregistered center and bearing tolerances, not four claims of mathematically different contact graphs or optimizers. The rounded arm wins same-seed exact width 14/16 versus hard-only and 15/16 versus equal-area growth. This supplies independent evidence for the method at n26, not authorization for a production size.

Independent pinned v20 Decimal, Python repr, pandas round-trip, and pandas default checks cover all 57 saved CSVs. Timestamp-free raw native chunks retain the shared-start and shape-change traces; their intermediate geometry is not submitted or scored. Runtime telemetry is separate from the canonical geometry/receipt. Replay from `Co_Kaggle/g9`:
```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
D=/tmp/n26-soft-rigid-replay
python -m autoresearch.temp8.dotty_1.n26_soft_rigid.run "$D"
python -m autoresearch.temp8.dotty_1.target318.witness_audit "$D/final"
python -m autoresearch.temp8.dotty_1.n26_soft_rigid.summary "$D/final" "$D/outcome.json"
diff -qr --exclude=receipt.json autoresearch/temp8/dotty_1/n26_soft_rigid/final "$D/final"
```
For a cheaper replay, copy or link the saved `native_chunks/` and `native_cpu.json` into the scratch folder and pass `--finalize-only`. This reconstructs the exact stored endpoints and all analyses without repeating the native search.

## Archived evidence

From `Co_Kaggle/g9`, with the pinned Submission 13 bytes at `submission_13.csv`, extract `tar -xJf autoresearch/temp8/dotty_1/check_0913/shape-transfer-evidence.tar.xz -C autoresearch/temp8`. Archive SHA-256 `731d71986d0689de6844b268bb91e669dcd083eef5988004c7ad2ff51a0369e0`. The 1.6 MB n26 receipt is generated, not stored; digest is pinned in the compact `outcome.json`.
