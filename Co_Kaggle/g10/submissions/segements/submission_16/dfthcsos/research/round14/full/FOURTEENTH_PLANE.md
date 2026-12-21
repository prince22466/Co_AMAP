# Round 14: a fourteenth exact FeMoCo lookup plane

The fixed FeMoCo76o113e FCIDUMP, shift matrix, beta_1, tree,
ten-bit chart, compiler convention and official verifier are unchanged.
This is the separate high-rank track, not a compact 30× candidate.

We restart from the fully verified thirteen-plane archive, with 0.029391
mHa of two-body margin. Compare two bounded branches under the same
deterministic 25-proposal ceiling: extend from the original words, or
restore chemistry margin before the extension. The latter preserves
all thirteen complete and twelve partial labels throughout exact two-body
repair, then separately improves the one-body words under those same
locks. Both branches use the actual 20 mHa cap and ordinary verifier
gates. The label proposals themselves are generated from each branch's
words, not assumed identical.

## Reproduce

From the [Round 13 recipe](../../round13/full/THIRTEENTH_PLANE.md), pin
`THIRTEEN` to the generated `thirteenth-direct.npz`:
`0b15ca656c6329b52afc523c584180932e3697ec0e6747e62229e540ba33b65f`.
Use the same hydrated FCIDUMP:
`e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd`.
Set `OUT` to a new scratch output directory. Thread and allocator
limits do not modify shots, seed or scoring.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export RAYON_NUM_THREADS=1 MALLOC_ARENA_MAX=2
HERE="$P/research/round14/full"
R3="$P/research/round3"; R4="$P/research/round4"; R6="$P/research/round6"
export PYTHONPATH="$HERE:$R3/precision:$R6/look:$PYTHONPATH"

python "$R6/look/extend_plane.py" "$THIRTEEN" "$HERE/start.json" \
       "$OUT/unrepaired.npz" --trials 25 --e2-cap .020 > "$OUT/unrepaired.log"
python "$HERE/repair_fourteenth.py" "$THIRTEEN" "$HERE/start.json" \
       "$OUT/repair.npz" --steps 26 --repair-steps 26 > "$OUT/repair.log"
tail -1 "$OUT/repair.log" > "$OUT/repair.json"
python "$R6/look/repair_h1.py" "$OUT/repair.npz" "$OUT/repair.json" \
       "$OUT/repair-h1.npz" --steps 26 > "$OUT/repair-h1.log"
python "$R6/look/extend_plane.py" "$OUT/repair-h1.npz" "$OUT/repair-h1.log" \
       "$OUT/fourteenth-direct.npz" --trials 25 --e2-cap .020 > "$OUT/extension.log"
```

All derived binaries and circuits are generated locally, not tracked.

## Matched branches

| From same pinned input | E1 (mHa) | E2 (mHa) | Forward ANGLE T |
|---|---:|---:|---:|
| Round 13 input | 13.046127 | 19.970609 | 22,882 |
| Selected two-body repair (step 13) | 11.739826 | 19.877066 | 22,882 |
| One-body polish | 6.570723 | 19.877066 | 22,882 |

The two-body trajectory reached 19.823087 mHa late in the repair,
but the checkpoint selector minimizes the exact static score among
checkpoints inside the 19.900 mHa research margin. The one-body polish
then lowers E1 without changing E2, λeff or the forward lookup bill.

The unrepaired branch checks all **20** unique proposals available
under the 25-proposal ceiling (after per-pair label deduplication);
all fail the 20 mHa cap, with best E2 = **20.035991 mHa**.
The repaired branch finds a passing, score-improving trial immediately:
add a fourteenth plane at columns **44 and 49**, lock it alongside all
previous planes, and use the standard early stop as soon as the static
score improves by 0.1% with the stated chemistry margins.
The new plane lowers ANGLE 9 from 1,522 to 1,490 forward Toffolis
and changes no other circuit's gate count. Peak ANGLE Q remains 126.
The search comparison establishes that repair restored local numerical
headroom here; it does not identify a path to 30×.

[Unrepaired screen](unrepaired.log) ·
[Two-body repair](repair.log) ·
[One-body polish](repair-h1.log) ·
[Selected extension](extension.log) ·
[Emitted gate counts](fourteenth-counts.log)

## Verification

```bash
python "$R4/precision/prefix_dfs.py" "$OUT/fourteenth-direct.npz" "$OUT/fourteenth" \
       --brot 10 --batch-size 5 --low-width 6 --bank-bits 5 --compress-output
python "$P/check_words.py" "$OUT/fourteenth"
python -m dfthcsos.verify "$OUT/fourteenth" > "$OUT/fourteenth-official.json"
python "$HERE/audit_fourteenth.py" "$THIRTEEN" "$OUT/fourteenth/submission.npz" \
       "$FCIDUMP" "$OUT/fourteenth-official.json"
```

[Independent dirty-word and undo check](fourteenth-dirty.log) passed
all **491,520** applications over 15 circuits, 16,384 application
inputs and both forward and undo passes, including padding checks.

| Measurement | Round 13 | Round 14 |
|---|---:|---:|
| Verified cost | 1,824,802,091.0483656 | **1,822,662,860.055195** |
| Ratio vs official S14 | 1.83888412052× | **1.84104239015×** |
| Official default shots | 254,464 | 254,464 |
| Forward ANGLE Toffolis | 22,882 | **22,850** |
| Scored Toffolis | 54,244 | **54,180** |
| Scored Q / peak ANGLE Q | 681 / 126 | 681 / 126 |
| E1 (mHa) | 13.046127 | **12.752603** |
| E2 (mHa) | 19.970609 | **19.954904** |

The unchanged official verifier returned **PASS** using its default
64 shots per live address and canonical seed. Raw Λ=298.518424>49 and
E_gap=4.115698>3.914898, with λeff=49.399236 and 0.045096 mHa of
E2 margin. Cost is **0.11723% lower** than Round 13 and is still
**16.2951× above the 30× limit**. Canonical submission digest:
`7aabb9c64b8ce49582688b889856ad57bd479677baa355e53641693acf37db6b`.

The archive audit found only U and angle_words changed, at 76 one-body
and 2,166 two-body rows relative to the starting words. The audit
checks fixed data, the unchanged official receipt and score arithmetic;
it is not a second official shot replay.

[Official receipt](fourteenth-official.json) ·
[Byte and score audit](fourteenth-audit.json) ·
[Artifact digests](fourteenth-manifest.json)
