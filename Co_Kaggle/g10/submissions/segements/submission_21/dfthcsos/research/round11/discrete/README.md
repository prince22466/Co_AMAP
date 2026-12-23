# Discrete seven-bit training on the supplied near-feasible grouped dictionary

**No score gain.** We reduced S21 from 45 to 44 positive-semidefinite (PSD)
channels per group, retaining nine groups and 127 orbitals each. The best
native seven-bit fit reached **20.4013 mHa**, not the required **20 mHa**.
This is achieved two-body error, not a lower bound. No one-body, gap,
normalization or official-score pass is claimed.

This lane starts from the supplied FeMoCo angle words, not independently
trained chemistry. Only code and small numerical records are included.
Regenerate local checkpoints; do not redistribute them as original work.

| Actual seven-bit search | Matched frozen-word E2 | Trained E2 | Changed words | Quotient lookup cost/pass |
|---|---:|---:|---:|---:|
| Seven sampled passes, 32 accepted moves/pass | 20.5530 mHa | 20.5218 mHa | 224 | 4,578 |
| Twelve full passes, 256 accepted moves/pass | 20.5503 mHa | **20.4013 mHa** | 2,849 | 4,918 |

The same reference quotient compiler emits **4,280** Toffolis/pass for
unchanged words; the best specialized Round 04 compiler emits **3,556**.
The table reports actual operation counts in newly synthesized quotient
circuits, not lower bounds or official scores. Both trained dictionaries
fail the chemistry gate. Removing one channel saves only **81 non-lookup
Toffolis in total**, allowing 40 extra lookup Toffolis per pass (two
passes) to improve on Round 04 if normalization stays unchanged. Even
keeping its lookup cost and normalization would yield only 13.1424×.

## Methods and checks

- **Native lattice search.** Propose single ±1 unit angle-word changes modulo
  128. Reconstruct physical orbitals before scoring; do not fit unrestricted
  real angles and round after training. Alternate with PSD block coordinate
  fits using rank-44 within-group eigentruncation. For a changed packed
  row `dp`, the change to the reconstructed tensor is exactly
  `x dpᵀ + dp xᵀ + d dp dpᵀ`. A norm bound screens proposals before exact
  ranking; only exact improving moves are accepted. Each sweep rebuilds
  the tensor directly from all *integer* words and checks its error against
  the incremental loss. Frozen controls use identical total PSD sweep counts.
- **Weight-profiled local search.** For 72 sampled rows, evaluate the unchanged
  row and 150 integer alternatives, profiling the complete PSD rank-44
  group covariance separately on each proposed span with other groups
  fixed. Across four rounds, E2 fell to **20.5565 mHa**, including any
  further coefficient polishing. No claim that this beats the broad search.
- **Free-lookup control.** Public address bit 10 selects 195 two-body rows
  and no one-body rows. XOR that selector into the LSB of one raw angle:
  at most two extra CNOTs in adjacent batch-delta lookups, no new
  Toffolis or scratch. All 75 single-angle choices worsened E2 at fixed
  weights. Refit PSD weights for the four best; best **20.7061 mHa**,
  compared with **20.5521 mHa** for the matched unchanged words.
  This rejects this small family, not all cost-aware optimization.
- **Single-block relaxation.** On the 224-word checkpoint, fix eight
  groups and allow the remaining rank-44 PSD group to use arbitrary
  packed-pair channels, ignoring the 127-orbital restriction. The most
  optimistic case is group 8 (zero-based), **18.1379 mHa**. It identifies
  a group worth investigating, not a constructed factorization.

## Reproduce

Use the environment and unchanged official data from Round 01. From this
directory define `PKG` as the **absolute** path to the competition package
and `S21` as the **absolute** path to the supplied DFTHC-SOS directory.

```bash
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=1
D=$(mktemp -d)
args=(--verifier "$PKG/dfthcsos" --input "$S21/submission.npz")
python lattice.py "${args[@]}" --rounds 7 --rows 240 --cap 32 --out "$D/c44.json" --scratch "$D/c44.npz"
python lattice.py "${args[@]}" --rounds 12 --rows 1143 --cap 256 --out "$D/sweep.json" --scratch "$D/sweep.npz"
python controls.py "${args[@]}" --research "$S21/research" --sweeps 150 --scratch "$D/c44.npz" --out "$D/c44-control.json"
python controls.py "${args[@]}" --research "$S21/research" --sweeps 225 --scratch "$D/sweep.npz" --out "$D/sweep-control.json"
python profiler.py "${args[@]}" --rounds 4 --rows-per-group 2 --out "$D/prof.json"
python free_mask.py "${args[@]}" --out "$D/mask.json"
python group_room.py "${args[@]}" --scratch "$D/c44.npz" --out "$D/group-room.json"
```

All error values in the JSON are **Hartree** (1 Ha = 1,000 mHa).
The scripts assume the S21 FeMoCo shape and tree, and do not edit the
verifier, source data or any circuit on disk.
