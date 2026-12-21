# Fresh address-separable FeMoCo atlas

This experiment asks whether inexpensive high-address changes can generate a **whole two-body atlas**, rather than incrementally perturb an existing fit. It reuses no two-body rows; it copies the first 76 one-body words unchanged from the Round 20 combined diagnostic.

For a two-body row at actual address a=64h+ℓ, use the exact six-bit word W[a] = L[h mod K][ℓ] XOR H[h].
(W[a]=L_{h\bmod K}[ell]\mathbin{\mathrm{XOR}}H[h]).
The 64-row templates (L) come from top packed-Gram eigenmodes: unpack each mode to a symmetric orbital matrix, choose leading orbital eigendirections, and encode exactly in the competition's original Givens chart. Each high offset (H) is chosen from the same deterministic, randomly subsampled pool of target-derived word vectors and angular attenuations. The guided arm chooses offsets greedily based on the projected coverage of top packed modes, with diminishing returns for directions already captured. The random arm uses the same templates and candidate pool, with equal nonrepeat count and identical five PSD alternating sweeps from zero. The lookup identities are not a chemistry guarantee. In particular, changing an offset in a complete high window adds a pure-high term to the batch deltas; the first partly occupied window and final padding can still introduce mixed terms.

## Matched trials

Each cell is official **word-kernel E2** after equal fitting, not a full score. The lower bound is the group-aware PSD witness on the guided geometry. Costs in this table are exact-static quotient J8, peak ANGLE Q=128.

| Shape and banks | Guided E2 (Ha) | Random E2 (Ha) | Guided lower bound (Ha) | Guided J8 T/pass |
|---|---:|---:|---:|---:|
| R20/B31/C15, 1 bank | 9.244175 | 9.617751 | 8.212176 | 1603 |
| R20/B31/C15, 2 banks | 9.062375 | 9.632176 | 7.834303 | 1710 |
| R20/B31/C15, 4 banks | 8.511987 | 9.569620 | 7.610194 | 2159 |
| R20/B25/C15, 1 bank | 9.532412 | 10.016148 | 8.508414 | 1285 |

Guided offsets reduce E2 versus the same-template random arms by 3.9%, 5.9%, 11.1%, and 4.8% respectively, but all four are far past the 0.020 Ha gate. Their assembled ranks (235, 240, 250, and 219) also miss the fixed target's necessary rank 290. Adding banks raises expressivity but quickly costs more mixed lookup gates. This geometric rejection is for the tested constructions, not any general obstruction for separable lookup circuits.

In the one-bank B31 arm, the bounded layout sweep emits the same cheapest cost for guided and matched random: **1,604 T/pass, peak Q106, J7**, with 90,112 exact dirty/padding/XOR/undo checks per arm. The λ=52 projection is 123.825M, over the target.

A separate one-bank control shape B25 shortens the table from 696 to **576 addresses**: the final boundary lands exactly at 64-address alignment. Its independently emitted bounded best is **1,285 T/pass, peak Q128, J8**, with all 81,920 dirty/padding/XOR/undo checks passing. Its 112.691M λ=52 proxy still exceeds the 111.853M target (required λ ≤51.614). The shape and pool sample size also changed, so the layout contrast is not a causal isolation of padding alone. It does show how choosing a compatible address shape can reduce the bill of this representation. Native dormant-word completion on this aligned candidate had zero measured linear opportunities and could not reduce 1,285 T/pass. It preserved official word E2 and passed the independent dirty checks again. Neither the projection nor the circuit test constitutes the official score.

## Reproduce

Use the unchanged fixed FeMoCo target (S14 and pinned FCIDUMP), R20 combined diagnostic for its first 76 words, and pinned dependencies from [R13 exact b6](../../round13/sixbit/SIXTH_BIT_UNLOCK.md), [R18 spectral frame fitter](../../round18/lowrank/README.md), [R19 group witness](../../round19/witness/README.md), and [R19 mixed layout sweep](../../round19/precision/README.md). Add those modules to PYTHONPATH. Single-thread BLAS/OMP/Rayon.

```sh
python -m unittest -v test_separable_atlas
python separable_atlas.py "$S14" "$R20_COMBINED" "$OUT31" --banks 1 2 4 --emit
python separable_atlas.py "$S14" "$R20_COMBINED" "$OUT25" --shape 20 25 15 --banks 1 --samples 80 --emit
python layout_probe.py "$LAYOUTS31" "$OUT31/guided-bank1.npz" "$OUT31/random-bank1.npz"
python layout_probe.py "$LAYOUTS25" "$OUT25/guided-bank1.npz"
python native_completion.py "$OUT25/guided-bank1.npz" "$COMPLETED25" --rounds 2 --js 8 --check
```

Receipts pin the input hashes, generated angles, shape, resources, and test outcomes. No verifier modifications.
