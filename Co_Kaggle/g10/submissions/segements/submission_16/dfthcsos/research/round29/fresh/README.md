# Round 29: rebuilding fixed-width physical groups

Same fixed FeMoCo problem, official unmodified word semantics and chemistry/resource kernels. These are isolated diagnostics, not leaderboard scores. Each chemistry error must be ≤0.020 Ha. The first +3× resource budget is 691,620,776.85. No change to R33/B64/C28 shape here.

## Two attempted geometry changes

**Large row rebuild.** Find sixteen weak rows per group using the exact leave-one-out channel projection loss (|W_i|^2/(F F^T)^{-1}_{ii}), where (F) is the independent physical bank. Keep the rest, then refill two slots at a time from grouped residual eigendirections, fixed-target global residual modes and the original evacuated rows. A separate arm adds explicit (+/-) physical geodesic pairs. Shortlisting uses residual coupling, but admissions use the exact largest-positive rank-28 PSD capture of the newly bordered span. Rebuilding is accepted only if it beats the same unchanged bank with a coefficient refit.

**Projective variable projection.** Optimize a cohort of physical orbital directions on their unit spheres, reprofile the group coefficients at each step, quantize the candidate back to seven-bit tree words, and accept it only if exact decoded chemistry improves. The analytic physical derivative includes the envelope of the optimal PSD coefficient fit; its directional derivative agrees with centered finite differences. A second bounded “round” arm builds independent per-row integer proposals, greedily selects a subset with an **exact fixed-weight Gram error** calculation (including a possible two-row joint move), then refits and checks actual E2. This tests whether whole-cohort quantization had discarded individually useful moves. The warm arm has a same-starting-chart frozen control; it is not the same comparison as the plain projective test.

## Matched rebuilding and cold projective controls

Seed: R28 B64 adaptive raw chart, E2 **0.13400925169**, SHA-256 `dc80c343626015c3c8df671f9586ae94f42da91ca97d2ffc352b050b635974e5`.

| R33/B64/C28 arm | Exact decoded E2 (Ha) | Unrestricted physical-row union floor (Ha) |
| --- | ---: | ---: |
| Rebuild visit order, frozen geometry | 0.133771178 | 0.044177688 |
| Spectral 16-slot rebuilding | 0.133425023 | 0.044091158 |
| Same rebuilding, plus explicit paired geodesic candidates | 0.133425023 | 0.044091158 |
| Spectral-equivalent rebuild plus stock 20-visit metric wave | 0.131290412 | 0.043240526 |
| Plain projective visit order, two-pass frozen geometry | 0.133782232 | 0.044177688 |

Nine groups accepted the spectral rebuild; the explicit geodesic arm and spectral-only arm give byte-identical archives. No explicit pair survived into an accepted group. The two-ray candidate mechanism passed a known-answer test in which neither single ray has positive gain but the pair does; this is a scoped negative result on this molecule/seed, not a bug or a theorem against coupled rays. The stronger rebuild+wave result includes stock lattice optimization and is **not** a gain attributable to the unsuccessful explicit pair proposals. The control schedule replaces all projective visits by exact unchanged chart refits.

The rebuild+wave pre-physics table prices statically at 10,297 angle Toffolis/pass and 11.238850M in exact emitter T×Q arithmetic (λ ceiling 61.5384). Chemistry normalization and emitted lookup checks are separate from that table screen.

## Reproduction

Use single-threaded NumPy/SciPy/BLAS and the pinned original Submission 14 archive `$S14`. Define `$SEED64` above, and `$OUT` as a new output directory. Set `PYTHONPATH` to the earlier FeMoCo geometry/lookup modules (`quantized_pursuit`, `teacher_union`, `wave_profile`, `donor_reallocation`, `coupled_retract`, `paired_price`, `compact_qrom`). Let `$ORIENTED` identify the Round 28 `oriented_pages.py`.

```bash
python test_rebuild_geodesics.py
python test_projective_cohort.py
python rebuild_geodesics.py "$S14" "$SEED64" "$OUT/rebuild" \
  --drop 16 --cycles 1 --waves 20 --steps 35
python "$ORIENTED" "$OUT/rebuild/geodesic-wave.npz" "$OUT/rebuild-price" --J 5
python projective_cohort.py "$S14" "$SEED64" "$OUT/plain" --steps 23 --rows 38 --cycles 2
python projective_cohort.py "$S14" "$OUT/rebuild/geodesic-wave.npz" "$OUT/round" \
  --seed-sha 8c4920fc4c8e765aa8abf85a8493113958126cc7d2bfbd116509c348db81ef86 \
  --steps 26 --rows 48 --cycles 2 --arms frozen projective-round
```

Receipts are text only. Weights, circuits and fixed reference data are not included.

Plain projective two-pass result: **0.132154208 Ha** vs **0.133782232 Ha** matched frozen (1.22% lower), union floor **0.043459912 Ha**. Accepted geometry changed 751 row-visits across 20 successful group visits; a row touched twice counts twice. This is a genuine physical direction change, but does not beat the 0.131290412 rebuild+stock-wave chart.

### Rounding-aware winner

The same-start comparison from the rebuild+stock-wave chart was:

| Step | Fixed words | Projective + exact rounding mask |
| --- | ---: | ---: |
| Pass 1 exact E2 | 0.131213918 | 0.129971787 |
| Pass 2 exact E2 | 0.131184434 | 0.129153314 |
| After same three coefficient refits | 0.131114773 | **0.128928387** |

This is **1.67% lower E2** than the same-start frozen control, or **3.79% lower** than the original B64 seed. The rounded arm moved 1,259 row-visits and improved every one of its 66 group visits; 60 best accepted proposals used the exact subset mask rather than a whole-cohort quantized candidate. This is a within-visit comparison of offered proposals, not a separately trained same-seed plain-projective control. The unrestricted union floor is **0.042354337 Ha**. Raw chart SHA-256 `48effd42846a29e26ebb7a41c309dfc210ef340e7593eb17d4a9856fe1bc0cd5`. The real raw table costs 10,236 T/pass in the exact static emitter count, 61 lower than its rebuild+wave starting table; measured physical lambda and actual dirty-checked cost remain separate.

For the physical replay, define `$PROFILE` as the earlier directory containing `normalize_light.py` and `$ONEBODY` as the directory containing `polish_e1.py`. The latter uses exact decoded one-body assignment and offset repolishing without altering the two-body representation:

```bash
python "$PROFILE/normalize_light.py" "$OUT/round/projective-round.npz" \
  "$OUT/round/receipt.json" projective-round "$OUT/normalized64"
python "$ORIENTED" "$OUT/normalized64/chart.npz" "$OUT/normalized-price" --J 5
TQ=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["plans"][0]["cost_TQ"]+45000)' "$OUT/normalized-price/receipt.json")
python "$ONEBODY/polish_e1.py" "$OUT/normalized64/chart.npz" "$OUT/polished64" \
  --arms alternating --iterations 32 --rounds 18 --max-cost-product "$TQ" --stop-at-E1 .0178
python "$ORIENTED" "$OUT/polished64/alternating.npz" "$OUT/exact64" --J 5 --emit
```

### Exact physically normalized B64 alternate

- **E1 0.01776970309 Ha, pass; E2 0.12892838693 Ha, fail.**
- Raw Λ **345.98450534**, gap **5.34210032 Ha** in domain, effective λ **60.56426207**.
- **10,238** angle Toffolis per pass, **28,407** total Toffolis, **122** peak angle qubits, **394** scored qubits.
- **491,520** independent dirty/padded XOR and undo checks passed. The unchanged resource and chemistry APIs agreed with the emitted lookup and actual word table.
- Exact pre-rejection cost **677,856,903.09**, **13.764M** below the first-milestone cap (conditional 4.950307× only if E2 passed). No full-verifier score claimed.
- Final normalized chart SHA-256 `7b71b9f31cc4ce90da930fab56661dc4cbd70218f4bcd2523f792fc038c5908e`.

This is a validated B64 alternate and confirms a useful same-width rounding-aware method, not the round's strongest chemistry chart.
