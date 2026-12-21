# Round 12: a twelfth exact high-only FeMoCo lookup plane

The fixed FeMoCo76o113e FCIDUMP, shift matrix, beta_1, tree,
ten-bit chart, compiler convention and official verifier are unchanged.
This is the separate high-rank track, not a compact 30× candidate.

We restarted from the fully verified Round 11 eleven-plane archive.
The direct deterministic search keeps the eleven previous complete
and twelve partial constraints. For each disjoint candidate endpoint
pair at stride five, the search uses exact chemistry for two-body
moves and checks the full word metrics before accepting. A previous
partial run had used an extra 19.97 mHa research margin. Here the
initial direct screen uses the actual unchanged 20.00 mHa chemistry
gate, keeping any candidate at or below it; all other ordinary
checks still apply, and a projected score is not a verified score.

## Reproduce

From the [Round 11 recipe](../../round11/verified/EXTRA_PLANES.md), pin
`ELEVEN` to the unmodified generated eleventh-plane NPZ
(`45505b092e24a188d20d7760ac359fe73955e51edd4d320f5b38f5fce0ffa6f1`).
Use the same hydrated FCIDUMP
(`e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd`)
and Python paths. Set `OUT` to a new scratch output directory. The thread
and allocator limits below control memory, not shots, seed or scoring.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export RAYON_NUM_THREADS=1 MALLOC_ARENA_MAX=2
HERE="$P/research/round12/full"
R4="$P/research/round4"
R6="$P/research/round6"

python "$R6/look/extend_plane.py" "$ELEVEN" "$HERE/start.json" \
       "$OUT/twelfth-direct.npz" --trials 25 --e2-cap .020 \
       > "$OUT/direct.log"
python "$R4/precision/prefix_dfs.py" "$OUT/twelfth-direct.npz" "$OUT/twelfth" \
       --brot 10 --batch-size 5 --low-width 6 --bank-bits 5 --compress-output
python "$P/check_words.py" "$OUT/twelfth"
python -m dfthcsos.verify "$OUT/twelfth" > "$OUT/twelfth-official.json"
python "$HERE/audit_twelfth.py" "$ELEVEN" "$OUT/twelfth/submission.npz" \
       "$FCIDUMP" "$OUT/twelfth-official.json"
```

All derived binaries and circuits are generated locally, not tracked.

## Bounded search and exact lookup

Of the first 25 scored proposals, 23 had E2 above 20.00 mHa. Trials
eight and nine both passed by moving columns 68 and 73. The two
variants differ only in one-body choices and have the same T count,
E2 and score. The earlier deterministic variant has the smaller E1,
changes 2,265 input rows and holds all prior parity locks. Its E2
is just 0.008216 mHa below the chemistry ceiling.

Only lookup circuits 13 and 14 differ in bytes from the eleven-plane
incumbent; the count goes down by 32 on circuit 14. The same 126
peak lookup qubits suffice. The independent functional check exhausts
all addresses and four dirty input words per address, in forward and
undo: 15 circuits × 16,384 inputs × 2 = 491,520 applications, with exact
zero-address padding behavior, workspace cleanup and phase. See the
[direct screen](direct.log), [emitted gate counts](twelfth-counts.log),
[dirty-word log](twelfth-dirty.log), and [fixed artifact digests](twelfth-manifest.json).

## Official default replay

| Measurement | Round 11 | Round 12 |
|---|---:|---:|
| Verified cost | 1,829,245,306.9017649 | **1,827,240,911.1223063** |
| Ratio vs official S14 | 1.83441749210× | **1.83642976024×** |
| Official default shots | 254,464 | 254,464 |
| Forward ANGLE Toffolis | 22,946 | **22,914** |
| Scored Toffolis | 54,372 | **54,308** |
| Scored Q / peak ANGLE Q | 681 / 126 | 681 / 126 |
| E1 (mHa) | 15.604992 | 18.380186 |
| E2 (mHa) | 19.931351 | 19.991784 |

The unchanged verifier returned **PASS** using its default 64 shots
per live address and default canonical seed. Lambda and gap pass:
raw Λ=298.519641>49, E_gap=4.116915>3.914898, and the normalized
objective uses λeff=49.406591. The measured cost is **0.1096% lower**
than Round 11 and remains **16.336× over the 30× limit**. The resulting
canonical submission digest is
`967b6f6c3c16e8f60e82a0291d2f53bca7d6862dd0d75efd285edcc4aad87462`.

The [official receipt](twelfth-official.json) records the full replay.
The separate [byte and arithmetic audit](twelfth-audit.json)
checks the unchanged arrays and counts; only U and angle_words differ,
with 40 changed one-body rows and 2,225 two-body rows. This audit is
not a second full replay.
