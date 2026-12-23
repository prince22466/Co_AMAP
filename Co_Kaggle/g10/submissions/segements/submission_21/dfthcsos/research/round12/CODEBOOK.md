# Resource-constrained native seven-bit angle codebooks (FeMoCo)

**Result: the arithmetic fits, the chemistry does not.** A 2,644-Toffoli/pass lookup design passes independent correctness checks at 128 qubits. The full two-body error is **2.024666 Ha** (limit **0.020 Ha**), so this is not a new score. The 2,682/pass target only applies at the incumbent normalization and scored qubit count.

## What was measured

The raw angle word at each address has seven bits. The first design fits two short integer tables with shared entries and uses their XOR as the raw word. Adjacent five-angle batch deltas inherit this same two-table form. Two clean reversible lookup trees directly implement each delta. Raw entries, not just the input-independent part of a gate count, are fitted from the outset.

The first objective weights angular deviation by the squared incoming amplitude of each tree rotation and by coefficient norm; this is only an initialization surrogate. All error numbers below are computed after reconstructing the actual quantized FeMoCo orbitals. The **floor** permits arbitrary real covariance *across* groups for that fixed orbital span; it is deliberately optimistic, not an impossibility proof for other shared codebooks.

| Laws for the raw seven-bit angle | Actual lookup Toffolis/pass | Optimistic E2 floor (Ha) |
|---|---:|---:|
| Supplied dictionary; Round 04 lookup | 3,556 | 0.012381 |
| All bits shared: 39 high-address rows XOR 128 residue rows | 2,475 | 3.775860 |
| Upper 6 bits exact; share 1 low bit | 4,080 | 0.199396 |
| Upper 5 bits exact; share 2 low bits | 3,600 | 0.445402 |
| Upper 4 bits exact; share 3 low bits | 3,000 | 1.014509 |
| Upper 3 bits exact; share 4 low bits | 2,400 | 2.621979 |
| As above, but also protect all bits in first raw batch | 2,644 | 1.264283 |
| Same protected batch; after loss-driven shared-cell tuning | **2,644** | **1.250270** |

The 2,475 variant uses only 52 wires and passes the independent circuit tests. To choose the extra protected batch, we checked the actual cost of each transition between exact and shared raw angles, including reusing the checked Round 04 circuit for exact unchanged transitions. Only four of 32,768 raw-batch masks meet the conditional cost cap with this compiler. After protecting the first batch, the exact accounting is 244 + 320 + 13×160, not fifteen identical cheap lookups.

**Chemistry-aware discrete training.** On the best arrangement, ten blockwise PSD coefficient-fitting sweeps gave 2.041212 Ha. Keeping those legal coefficients fixed, twelve accepted updates flipped bits in shared table cells (changing several addresses together). The angular derivative ranks proposals; only a measured drop in the full grouped PSD E2 accepts an update. Error fell to 2.024666 Ha; its 1.250270-Ha unrestricted floor is still 62.5 times the acceptable error. Rebuilding the full four-index ERI via the official math functions independently matched the packed E2 within 2.7e−15 Ha. Each of the 15 final lookup circuits passed all 54,855 independent address/target/scratch/phase test cases. E1 and the full competition score were not evaluated because E2 already fails.

## Reproduce

Use the pinned Round 01 verifier environment and the same supplied S21 folder. Set `D` to the directory containing these scripts. All generated files belong in a new scratch directory; no verifier or released binary is changed. `H` denotes the locally regenerated Round 04 high-cache circuit directory (see Round 04's rebuild recipe).

```bash
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=1
X=$(mktemp -d)
R="$S21/research/round01"
V="$PKG/dfthcsos"
python "$D/codebook.py" --verifier "$V" --candidate "$S21" --low 5 --overlap 2 \
  --init independent --out "$X/model-5-2.json" --local-circuits "$X/full"
python "$R/check_angle_xor.py" "$X/full" --basis --seed 241
python "$D/low_planes.py" --verifier "$V" --candidate "$S21" --planes 1 2 3 4 \
  --out "$X/plane-screen.json" --save-local "$X/low"
python "$R/check_angle_xor.py" "$X/low/planes-4" --basis --seed 241
python "$D/selective_planes.py" --verifier "$V" --candidate "$S21" \
  --fit-words "$X/low/planes-4/submission.npz" --top 4 \
  --anchor-cost "$S21/research/round04/receipts/high-cache-circuits.json" \
  --out "$X/selective-planes-4.json"
python "$D/train_shared_cells.py" --verifier "$V" --candidate "$S21" --steps 12 \
  --fit-words "$X/low/planes-4/submission.npz" --local-words "$X/trained-words.npz" \
  --local-circuits "$X/trained" --r04-first-lane "$H/angle_k_0.kmb" \
  --output "$X/trained-shared.json"
python "$R/check_angle_xor.py" "$X/trained" --basis --seed 241
python "$D/audit_shared.py" --verifier "$V" --candidate "$S21" \
  --initial "$X/low/planes-4/submission.npz" --trained "$X/trained-words.npz" \
  --receipt "$X/trained-shared.json" --out "$X/trained-full-eri.json"
```

Receipts include actual per-lane resources, exact full-target chemistry, all twelve training checkpoints, the independent full-ERI audit, and independent circuit checks. No external chemistry, submission-ready file, or new official score is claimed.
