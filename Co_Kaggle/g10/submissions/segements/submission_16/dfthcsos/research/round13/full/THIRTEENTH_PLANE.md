# Round 13: restore chemistry margin before adding one exact lookup plane

The fixed FeMoCo76o113e FCIDUMP, shift matrix, beta_1, tree,
ten-bit chart, compiler convention and official verifier are unchanged.
This is the separate high-rank track, not a compact 30× candidate.

The verified Round 12 input had only 0.008216 mHa of two-body
error margin. Test a bounded two-stage local repair, then a matched
direct 25-proposal extra-plane screen. The first stage uses exact H2
residual and spectral quantities after each trial and holds all
twelve complete and twelve partial parity locks. The second stage only
moves one-body words under the same locks, improving E1 without
changing E2 or normalization. The discrete proposals use the same
fixed orbital chart and retain all coefficients.

## Reproduce

From the [Round 12 recipe](../../round12/full/TWELFTH_PLANE.md), pin
`TWELVE` to the unmodified generated twelfth-plane NPZ
(`387a459ec9043ffd551c47090f946ac8b0a155e7ca75269c3a8b5b81a40af718`).
Use the same hydrated FCIDUMP
(`e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd`)
and Python paths, additionally adding Round 3 precision for the exact
gap tracker. Set `OUT` to a new scratch output directory. The thread
and allocator limits control memory, not shots, seed or scoring.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export RAYON_NUM_THREADS=1 MALLOC_ARENA_MAX=2
HERE="$P/research/round13/full"
R3="$P/research/round3"; R4="$P/research/round4"; R6="$P/research/round6"
export PYTHONPATH="$HERE:$R3/precision:$R6/look:$PYTHONPATH"

python "$R6/look/extend_plane.py" "$TWELVE" "$HERE/start.json" \
       "$OUT/no-repair.npz" --trials 25 --e2-cap .020 > "$OUT/no-repair.log"
python "$HERE/repair_thirteenth.py" "$TWELVE" "$HERE/start.json" \
       "$OUT/repair.npz" --steps 20 --repair-steps 20 > "$OUT/repair.log"
tail -1 "$OUT/repair.log" > "$OUT/repair.json"
python "$R6/look/repair_h1.py" "$OUT/repair.npz" "$OUT/repair.json" \
       "$OUT/repair-h1.npz" --steps 24 > "$OUT/repair-h1.log"
python "$R6/look/extend_plane.py" "$OUT/repair-h1.npz" "$OUT/repair-h1.log" \
       "$OUT/thirteenth-direct.npz" --trials 25 --e2-cap .020 > "$OUT/extension.log"
python "$R4/precision/prefix_dfs.py" "$OUT/thirteenth-direct.npz" "$OUT/thirteenth" \
       --brot 10 --batch-size 5 --low-width 6 --bank-bits 5 --compress-output
python "$P/check_words.py" "$OUT/thirteenth"
python -m dfthcsos.verify "$OUT/thirteenth" > "$OUT/thirteenth-official.json"
python "$HERE/audit_thirteenth.py" "$TWELVE" "$OUT/thirteenth/submission.npz" \
       "$FCIDUMP" "$OUT/thirteenth-official.json"
```

All derived binaries and circuits are generated locally, not tracked.

## Repair and control

| From same pinned input | E1 (mHa) | E2 (mHa) | Forward ANGLE T |
|---|---:|---:|---:|
| Round 12 input | 18.380186 | 19.991784 | 22,914 |
| Selected exact two-body repair checkpoint | 14.772477 | 19.896376 | 22,914 |
| One-body polish on that checkpoint | 7.631947 | 19.896376 | 22,914 |

The two-body trajectory reached 19.843415 mHa at step 20, but the
deterministic selector used the lower-score step-7 checkpoint; all
steps preserved the twelve complete and twelve partial parity locks.
The separate one-body iterations changed only the basis words.
It changes E1, not E2, λeff, or the pre-extension lookup bill.
These comparisons are exact word metrics and static lookup counts,
not separate full official scores.

[Original-word control](no-repair.log) ·
[Two-body repair trace](repair.log) ·
[One-body repair receipt](repair-h1.log).

The direct control rejected all 24 unique proposals after label
deduplication (requested limit 25); its best E2 was 20.054842 mHa.
The repaired pipeline used the same deterministic limit, but re-scored
and re-generated proposals from the changed words. It had **9
word passes in 25 proposals**. The lowest exact static objective
selected edge columns **58 and 63**, trial 2; trial 3 tied the score
but had worse E1. That winning new plane uses the existing 126-peak
lookup-qubit layout and reduces forward Toffolis from 22,914 to
22,882. [Exact repaired search trace](extension.log).

The controlled comparison supports the value of restoring numerical
margin before adding another locked plane; it is not a guarantee of
further progress. The original source SHA and all thirteen complete
plus twelve retained partial locks are recorded in the word receipt.

## Official default replay

| Measurement | Round 12 | Round 13 |
|---|---:|---:|
| Verified cost | 1,827,240,911.1223063 | **1,824,802,091.0483656** |
| Ratio vs official S14 | 1.83642976024× | **1.83888412052×** |
| Official default shots | 254,464 | 254,464 |
| Forward ANGLE Toffolis | 22,914 | **22,882** |
| Scored Toffolis | 54,308 | **54,244** |
| Scored Q / peak ANGLE Q | 681 / 126 | 681 / 126 |
| E1 (mHa) | 18.380186 | **13.046127** |
| E2 (mHa) | 19.991784 | **19.970609** |

The unchanged verifier returned **PASS** using its default 64 shots
per live address and default canonical seed. Lambda and gap pass:
raw Λ=298.518362>49, E_gap=4.115636>3.914898, and the normalized
objective uses λeff=49.398863. Cost is **0.1335% lower** than Round 12
and remains **16.314× over the 30× limit**. Chemistry margin rises
to **0.029391 mHa**, still narrow. The canonical submission digest is
`6649126ea920ee77861e5e8df12abcca869adadfe1c043fe2ba83fd1e8a2de14`.

Separate exhaustive circuit checks passed all 15 × 16,384 × 2 =
**491,520** dirty-word, address/padding, workspace, phase and undo
applications. The byte audit verifies that only U and angle_words
changed, with 76 changed one-body rows and 2,168 changed two-body
rows in the final archive versus the original twelfth-plane words. It is not
a second full shot replay.

[Official receipt](thirteenth-official.json) ·
[Byte and score audit](thirteenth-audit.json) ·
[Lookup replay](thirteenth-dirty.log) ·
[Emitted gate counts](thirteenth-counts.log) ·
[Artifact digests](thirteenth-manifest.json).
