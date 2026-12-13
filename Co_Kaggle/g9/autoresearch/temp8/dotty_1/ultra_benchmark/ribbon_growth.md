# Blind recovery: n=54 → n=55 by rebuilding the diagonal ribbon

**Decision: no recovery, no transfer and no S14 offer.** The baseline for the recovery fraction is the exact side-8 grid. The sealed n=55 scalar reference is 7.945771007503920; the 90% gate is **7.951193906753528**. Even the best candidate was longer than 8.

Only S13 n=54 coordinates were used, with raw-literal row SHA-256 `601c51fb28904772d2f9034ef55785686f2362ebb2c5cee32f4ec9a529edf36f`. The replay reader returns immediately at n=54's 54th row. The original, unchanged n=54 pose text passed v20 at **7.8466671928434963868**; converting this near-touching donor to binary floats and explicitly formatting 17 significant digits before scoring can fail. The final candidate witnesses are separately checked on their *actual saved decimal CSV bytes*, pandas round-trip, and default pandas parse-and-save.

## 1. Cooperative inventory exchange and arclength growth

There are 38 axial squares and 16 same-bearing diagonal squares in the donor. Sort neighboring pairs along the rotated band. Rebuild both strands as arclength-quantile sequences, redistributing all their sites instead of carrying one new square along a route. The new arrangements try 14–19 tilted sites; the two axial staircases exchange sites accordingly. Every moved cohort grows in concert before a full bearing/center release with all square sides restored to one. Compare to an equally long direct add-one schedule from the same donor.

- Ten matched trials per arm, 70 verified through all local v20 parser routes.
- Direct: **8.000000141125877**. Best cooperative (14 tilted slots): **8.000000144512953**. Not a meaningful difference, and neither beats grid.
- Five warped n=54 self-recovery runs, with no count change, also fail to recover the original compact basin: best **8.000400281280324**. This diagnoses the large arclength reseed, not the feasibility of n=55.

## 2. Build strand spans from the walls instead of the donor's arc

At the target (L), a unit tile at angle (a) has allowed coordinate radius ((L-|\sin a|-|\cos a|)/2). For each chosen transverse coordinate (u), intersect the two world-coordinate inequalities for (u\cos a-v\sin a) and (u\sin a+v\cos a) to get the full available interval in (v). The donor's two median transects each have (v)-span **7.9820388309** at the target, just short of the **8** center span needed by nine unbent unit squares at fixed (u). This only rules out that fixed-angle/fixed-transverse coordinate; it is not a packing-wide bound. A sampled bearing of ~35.0174° with transverse coordinates ±0.5 opens a nine-site span (the donor bearing magnitude is ~34.735°). Construct independent layouts using computed intervals and match staircase rows to their ribs before all poses can move.

- **1,620** generated span profiles, **27** retained (nine each of 16/17/18 oriented tiles). All **54** polished candidates passed the three exact validation routes.
- Best full-unit control **8.002901918018578**; matched temporary ribbon growth **8.004907484631223**. Still worse than the direct add-one experiment and the grid. No transfer or upload.

## Replay

From repository `Co_Kaggle/g9`:
```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
D=autoresearch.temp8.dotty_1.ultra_benchmark
python -Wignore -m "$D.ribbon_growth" submissions/submission_13.csv ribbon_growth
python -Wignore -m "$D.ribbon_span" submissions/submission_13.csv ribbon_span
```

Receipts: `ribbon_growth/receipt.json` and `ribbon_span/receipt.json`. Representative witnesses: `ribbon_growth/best_direct_55.csv` (SHA-256 `3f24577bd6a2111f4de9ecb4417970306436f026ea3ef17372a58b5fdd6008f2`), `ribbon_growth/best_ribbon14_55.csv` (`c77c88c0247e7313857ca207f799d31a5e3a5cc9fc4e4d2d733802094c1845f3`), `ribbon_span/matched_full_unit_best.csv` (`4fce3cefc9bdf704694fe84f3b95b1f2df22e0ca7c4a434a5ad0586000715271`), and `ribbon_span/ribbon_growth_best.csv` (`ec53a65d556314cf7932c958e6e31412c0a07f1b25ddd2f6ef905dacfe7b2989`). None are offers. No external coordinates or Kaggle action.
