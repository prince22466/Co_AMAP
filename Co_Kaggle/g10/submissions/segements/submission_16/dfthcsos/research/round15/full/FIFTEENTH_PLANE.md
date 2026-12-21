# Round 15: one additional exact FeMoCo lookup plane

This is the bounded secondary, high-rank track. It retains the original
FeMoCo76o113e FCIDUMP, shift matrix, beta_1, tree, ten-bit chart and
unmodified verifier. This is not a compact 30× candidate.

Both branches start from the independently audited R14 full verifier
pass. Compare direct extra-plane search to restoration of molecular
margin by exact, lock-preserving two-body optimization followed by
one-body polish. The same 25-trial ceiling and 20 mHa chemistry cap apply
to both; proposal words are generated from each branch's own checkpoint.

## Reproduce

From the [Round 14 recipe](../../round14/full/FOURTEENTH_PLANE.md), set
`FOURTEEN` to the generated `fourteenth-direct.npz`:
`9030e117aa3c72d6bb3c7d9c610113bdfb18b564a4a518f5fdc124fd207f571c`.
Use the same hydrated FCIDUMP
(`e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd`).
Set `OUT` to a new scratch output directory. Threads and allocator do
not alter the verifier's default shots, data, or scoring.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export RAYON_NUM_THREADS=1 MALLOC_ARENA_MAX=2
HERE="$P/research/round15/full"
R3="$P/research/round3"; R4="$P/research/round4"; R6="$P/research/round6"
export PYTHONPATH="$HERE:$R3/precision:$R6/look:$PYTHONPATH"

python "$R6/look/extend_plane.py" "$FOURTEEN" "$HERE/start.json" \
       "$OUT/unrepaired.npz" --trials 25 --e2-cap .020 > "$OUT/unrepaired.log"
python "$HERE/repair_fifteenth.py" "$FOURTEEN" "$HERE/start.json" \
       "$OUT/repair.npz" --steps 26 --repair-steps 26 > "$OUT/repair.log"
tail -1 "$OUT/repair.log" > "$OUT/repair.json"
python "$R6/look/repair_h1.py" "$OUT/repair.npz" "$OUT/repair.json" \
       "$OUT/repair-h1.npz" --steps 26 > "$OUT/repair-h1.log"
python "$R6/look/extend_plane.py" "$OUT/repair-h1.npz" "$OUT/repair-h1.log" \
       "$OUT/fifteenth-direct.npz" --trials 25 --e2-cap .020 > "$OUT/extension.log"
```

## Matched branches

| From same pinned input | E1 (mHa) | E2 (mHa) | Forward ANGLE T |
|---|---:|---:|---:|
| Round 14 input | 12.752603 | 19.954904 | 22,850 |
| Selected two-body repair (step 19) | 11.379697 | 19.806917 | 22,850 |
| One-body polish | 6.333247 | 19.806917 | 22,850 |
| Fifteenth-plane extension | 12.236722 | 19.889791 | 22,818 |

The two-body trajectory reached 19.777753 mHa later, but the
deterministic selector minimizes the exact static score among
checkpoints inside the 19.900 mHa research margin. The one-body polish
changes neither E2 nor λeff and preserves every existing lock.
The unrepaired branch checks all **15** available unique proposals;
all miss the 20 mHa gate (minimum E2 **20.046756 mHa**). The
repaired branch passes its first proposal, columns **51 and 56**, and
uses the standard early stop after a >0.1% static gain at the stated
margins. Only ANGLE 11 changes, from 1,490 to 1,458 forward Toffolis.
The checkpoint has 15 complete and 12 partial lookup locks.

[Unrepaired screen](unrepaired.log) ·
[Two-body repair](repair.log) ·
[One-body polish](repair-h1.log) ·
[Selected extension](extension.log) ·
[Emitted gate counts](fifteenth-counts.log)

## Verification

```bash
python "$R4/precision/prefix_dfs.py" "$OUT/fifteenth-direct.npz" "$OUT/fifteenth" \
       --brot 10 --batch-size 5 --low-width 6 --bank-bits 5 --compress-output
python "$P/check_words.py" "$OUT/fifteenth"
python -m dfthcsos.verify "$OUT/fifteenth" > "$OUT/fifteenth-official.json"
python "$HERE/audit_fifteenth.py" "$FOURTEEN" "$OUT/fifteenth/submission.npz" \
       "$FCIDUMP" "$OUT/fifteenth-official.json"
```

[Independent dirty-word and undo check](fifteenth-dirty.log) passed
all **491,520** applications over 15 circuits, 16,384 application
inputs and both forward and undo passes, including padding checks.

| Measurement | Round 14 | Round 15 |
|---|---:|---:|
| Verified cost | 1,822,662,860.055195 | **1,820,525,241.7632115** |
| Ratio vs official S14 | 1.84104239015× | **1.84320409920×** |
| Official default shots | 254,464 | 254,464 |
| Forward ANGLE Toffolis | 22,850 | **22,818** |
| Scored Toffolis | 54,180 | **54,116** |
| Scored Q / peak ANGLE Q | 681 / 126 | 681 / 126 |
| E1 (mHa) | 12.752603 | **12.236722** |
| E2 (mHa) | 19.954904 | **19.889791** |

The unmodified official verifier returned **PASS** using its default
64 shots per live address and canonical seed. Raw Λ=298.518493>49 and
E_gap=4.115767>3.914898, with λeff=49.399654 and 0.110209 mHa of
E2 margin. Cost is **0.11728% lower** than Round 14 and remains
**16.2760× above the 30× limit**. Canonical submission digest:
`2e26e8c6e2e9d07c8a5828db4bbd97d4601896bc818737bd5d6783a907a29c9c`.

The archive audit found only U and angle_words changed, at 76 one-body
and 2,429 two-body rows relative to the starting words. The audit
checks fixed data, the unchanged official receipt and score arithmetic;
it is not a second official shot replay.

For perspective, even setting ANGLE Toffolis to zero and optimistically
dropping all angle-specific qubits at fixed R15 λeff and non-ANGLE
resource schedule still leaves **264.332M** cost from 8,480 Toffolis and
631 qubits, **2.363×** above the target. That conditional lower bound
does not apply if the factorization or non-ANGLE stack is redesigned.

[Official receipt](fifteenth-official.json) ·
[Byte and score audit](fifteenth-audit.json) ·
[Artifact digests](fifteenth-manifest.json)
