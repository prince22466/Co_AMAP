# Reflecting-wall Fourier occupancy continuation

**No score offer.** This is a new from-scratch search trajectory with a strong blind small calibration, not an update to any existing S13 placement. The real predeclared n20 gate was side **<4.999** against the pinned grid fallback 5. A secondary nonaxis-lock check targeted n12 below 3.999 (fallback 4) and an analytic void experiment also targeted the pinned n17. All input centers came from scrambled Sobol points. No external coordinates or Kaggle upload.

## Why this differs from contact minimization

For a tile centered at x with unit axes u,v, the transform at k is exp(i k⋅x) sinc(k⋅u/2) sinc(k⋅v/2), where sinc(z)=sin(z)/z. For reflecting-square cosine mode (m,n), average the real plus/minus-frequency transforms (k=(mπ/L,nπ/L) and (mπ/L,−nπ/L)). Sum these coefficients over tiles and minimize finite band energy with exact analytic gradients and an independent wall penalty. This sees modes of *distributed voids and crowding*, not a list of active separating inequalities. Boundary reflection avoids a periodic contact across opposite walls.

For tiles inside the box, the infinite cosine-basis Parseval identity relates the sum to ∫ρ²=N+2Σ pair-overlap areas, where ρ counts occupied multiplicity. Finite, weighted bands are a surrogate, not a legality test. Increasing bandwidth 2→4→7→11 exposes near corners after reducing the lowest-frequency density error; geometry itself is not resized. Then run the identical hard SAT solver/LP repair used in the control. Only exact decimal group validation counts as a packing, even if its true side ends up above the working square.

Math controls: exact 3×3 tiling cancels nonconstant cosine modes (max residue ~1e−14); a doubled square versus two disjoint squares gives finite-band energy difference 7.8038984, close to the exact infinite-basis difference 8 under the implementation’s normalization. Independent central differences verify both uniform and templated gradients. An analytical n5 pinwheel verifies directly but never supplies rollout centers or labels.

## Matched blind outcomes

| Test | Fourier–SAT | Direct SAT |
| -- | -- | -- |
| n5, 2.708 recovery gate | **14/16**; best 2.7071068018 | 0/16; best 2.7677670841 |
| n10, 3.709 recovery gate | **3/12**; best 3.7083936080 | 0/12; best 3.7712266491 |
| n20, 4.999 real gate | 0/15; **14/15** reach 5 within 2e−6, best 5.0000000400 | 0/15; 1/15 reaches 5 within 2e−6, best 5.0000000400 |

Fourier wins 13/15 of paired n20 endpoints by >1e−6 in side. It also wins the predeclared tight n10 recovery target; it does not dominate n10's median. Both arms share the same Sobol poses and matched-order objective call budgets, not equal per-call CPU runtime. The best naive Fourier-SAT score still goes to the integer-grid fallback, even though several tiles retain nontrivial tilts. Do not equate “strong grid recovery” with a novel sub-grid topology or claim every angle collapsed to zero.

### Two checks against that failure
1. **Place the voids**, rather than simply ask for uniform density. Use the exact analytical pinwheel complement, scaled by the actual empty area L²−N, as the desired *low-mode* coefficient template. Fade it to zero before the finisher. n20 15 matched seeds still miss; separate n17 trial gets 4.7071068178 versus S13 4.6755300936. No hidden target coordinates.
2. **Carry angular labels through the handoff.** Any subinteger L has at most floor(L)² exactly axis-aligned squares: every such tile hits one distinct point of a generic unit-spaced lattice with only floor(L)² points inside. Thus n20 at 4.999 needs ≥4 off-axis tiles and n12 at 3.999 ≥3. On both arms choose the same quadrant-balanced labels from the initial seed, deliberately keep ≥12° folded on those labels through the broad phase and final SAT, then release them. The 12° floor is a deliberate search prior, **not** required by the counting argument. Best locked n20 Fourier 5.1020107115, direct 5.1428259196; released restores 5.0000000400, neither wins. Locked n12 Fourier 4.0213794998, after release 4.0000000300; no win. This excludes the tested trajectories, not n12/n20 packings or all other angle label choices.

All **190** saved rollout endpoints, and the analytical pinwheel, were independently read back through direct CSV, repr(float), and pandas-reserialized checksum-pinned v20 group routes. The useful result is a reproducible from-scratch recovery mechanism; do not scale these particular near-grid trajectories based only on low-mode loss.

## Replay from `Co_Kaggle/g9`

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p spectral_run
python -m autoresearch.temp8.dotty_1.ultra_spectral.fourier spectral_run/receipt.json --small 16 --medium 12 --target 15 --baseline submissions/submission_13.csv
python -m autoresearch.temp8.dotty_1.ultra_spectral.voids spectral_run/voids.json --baseline submissions/submission_13.csv
python -m autoresearch.temp8.dotty_1.ultra_spectral.lock spectral_run/lock.json --baseline submissions/submission_13.csv
python -m autoresearch.temp8.dotty_1.ultra_spectral.audit spectral_run --baseline submissions/submission_13.csv
```

The full receipts are generated on replay. The checked-in `audit.json` and `summary.json` preserve validation. Dotty_1 reproduced the independent audit byte-for-byte, and accepted all stored witness CSVs directly and through both pandas serializations.
