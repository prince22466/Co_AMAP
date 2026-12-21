# Round 11: full-precision high-only lookup plane extension

This work uses the original fixed FeMoCo, original angle chart, b10
weights and shifts, and the unchanged official evaluation. It improves
the high-R score incrementally, not the compact chemistry result or
the 30× threshold.

The archive and lock list come from Round 6's ten-full/twelve-partial
best. The direct exact molecular screen selects an eleventh complete
high-only LSB plane on edge columns 36 and 41 after the deterministic
first trial. The trial changes 2,253 rows and keeps the previous 22
full/partial locks. The score gain is not due to discretization or a
different shot protocol: the circuit score uses the same width and
count conventions. The first changed plane eliminates 32 forward
Toffolis and raises E2 from 19.861075 to 19.931351 mHa, inside 20 mHa.

Recreate the exact source archive using Round 6
[Coupled repair](../../round6/look/COUPLED_REPAIR.md). Hydrate the unchanged
FCIDUMP and verify its SHA256
`e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd`.
Set `P` to S16 dfthcsos, `V` to official verifier package parent, and
`TEN` to the R6-generated tenth-pass archive, SHA
`9106c22dfa0e208bbef0b654a1457765aa0df07f7d5113f878a493d236242bbf`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
R3="$P/research/round3"; R4="$P/research/round4"
R5="$P/research/round5"; R6="$P/research/round6"
R10="$P/research/round10"; R11="$P/research/round11"
HERE="$R11/verified"
export PYTHONPATH="$P:$P/research:$R3/precision:$R3/fit:$R3/budget:$R4/precision:$R4/budget:$R5/look:$R5/budget:$R6/look:$R10/arch:$V"
python "$R6/look/extend_plane.py" "$TEN" "$HERE/start.json" "$OUT/eleventh-direct.npz" --trials 25 > "$OUT/direct.log"
python "$R4/precision/prefix_dfs.py" "$OUT/eleventh-direct.npz" "$OUT/eleventh-candidate" --brot 10 --batch-size 5 --low-width 6 --bank-bits 5 --compress-output
python "$P/check_words.py" "$OUT/eleventh-candidate"
python -m dfthcsos.verify "$OUT/eleventh-candidate"
```

All derived NPZ binaries and circuits are generated locally, not tracked.

## Official replay

| Measurement | Round 6 best | Round 11 eleven-plane |
|---|---:|---:|
| Verified cost | 1,831,370,952.7719707 | **1,829,245,306.9017649** |
| Ratio vs official S14 | 1.83228831015× | **1.83441749210×** |
| Forward ANGLE Toffolis | 22,978 | **22,946** |
| Full scored Toffolis | 54,436 | **54,372** |
| Scored qubits / max ANGLE qubits | 681 / 126 | 681 / 126 |
| E1 (mHa) | 12.560320 | 15.604992 |
| E2 (mHa) | 19.861075 | 19.931351 |

The unchanged verifier returned **PASS, 254,464 shots** with its default 64
shots/address and canonical seed. The exact chemistry, raw Λ=298.518976>49,
E_gap=4.116250>3.914898, positive physical domain and actual 126-qubit width
all pass. The measured cost is **0.1161% lower than R6** and still about
**16.354× above** the 30× threshold. The separate dirty-word test passed
15 circuits × 16,384 inputs × 2 applications (491,520) including padding.

The first default replay was terminated while other tasks were running;
the successful retry used `RAYON_NUM_THREADS=1 MALLOC_ARENA_MAX=2`
runtime limits, not different verifier arguments, scoring inputs or seeds.
See the [official receipt](eleventh-official.json),
[manifest of exact archive and circuit hashes](eleventh-manifest.json),
[independent dirty-word log](eleventh-truth.log), and
[array-by-array comparison](array-equality.json).

## Controls

- The [unchanged-word layout sweep](layout-receipt.json) used Round 10's
  stock and mixed-address quotient bases with all allowed batch widths.
  The best matched the R6 layout exactly at 22,978 T/pass and J5; the
  quotient savings on the compact b5 tables did not transfer to these
  b10 words. Reproduce with
  `python "$HERE/pinned_layout.py" "$TEN" "$OUT/layout"`.
- The direct and coupled twelfth-plane attempts did not produce an
  archive this round. Concurrent tasks were terminated by the runtime
  before checkpoint. The [incomplete direct trace](twelfth-direct-incomplete.log)
  contains eight screened candidates; the smallest E2 reached
  19.991784 mHa, above the requested 19.97 mHa margin. The
  [incomplete repair trace](repair-incomplete.log) reached 19.836200 mHa
  within the original eleven-plane constraints, but does not support a
  twelfth-plane result. These are exploratory incomplete controls,
  not a claim of exhaustive rejection or mathematical impossibility.
