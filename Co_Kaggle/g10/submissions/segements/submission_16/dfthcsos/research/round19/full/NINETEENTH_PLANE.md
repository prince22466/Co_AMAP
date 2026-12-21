# Round 19: install the near-miss lock, then repair chemistry

This is the separate full-size FeMoCo fallback, not the route to 30×. Use the fixed R18 FeMoCo archive, unchanged symmetry shifts and original compiler/official verifier. The only modified archive arrays are angle words and associated decoded two-body orbitals. This experiment reverses the order used in R18: impose the proposed lookup lock first, retain it exactly, and then repair the two-body chemistry.

## Method and controls

Screen the three capacity-preserving disjoint pairs, with the same four first-body proposal scales as R18, deduplicating identical high-only parity targets per pair. Do not repair the middle edge [43,48], which would reduce the maximum attainable disjoint matching capacity. Use the unchanged word metric for the direct screen. Permit an internal provisional checkpoint only if E2 ≤22.5 mHa, E1 ≤19.9 mHa, the physical gap/normalization are in domain, and lookup cost has decreased. A provisional archive is not a valid submission.

| Disjoint pair | Unique direct trials | Direct word passes | Lowest direct E2 (mHa) | Entered repair |
|---|---:|---:|---:|---|
| [65,70] | 3 | 0 | 20.069107 | Yes |
| [38,43] | 2 | 0 | 20.225232 | No, E1 above 19.9 mHa screen |
| [48,53] | 1 | 0 | 20.222827 | No, E1 above 19.9 mHa screen |

The [capacity calculation](disjoint-capacity.json) leaves two disjoint edges available after selecting [65,70]. Pick the provisional [65,70] candidate by lowest E2 then static score. The provisional E1 is 16.805698 mHa. Repair proposes chemistry-only updates under a 32-step ceiling, forbidding odd changes on any old or new locked column and enforcing the safe angle domain. Each accepted update checks the exact incremental objective, one-body error, and spectral gates. Recheck with the unchanged official word evaluator at intervals and retain the minimum exact static cost strictly below R18 among passing checkpoints.

Step 7 is the first passing checkpoint and yields the lowest static cost: E2 **19.995030 mHa**, E1 **13.810818 mHa**, constant forward ANGLE count **22,691** (−32 vs R18). By step 12, E2 is **19.977281 mHa** at a higher static cost. Four of the six logged exact checkpoints pass; these are checkpoints of one repair path, not four independent trials. All **19 complete and 11 partial** lookup locks are explicitly checked in the selected words. The saved source archive SHA-256 is `8669488ef36f7fcc330e31409faec68005f97cade11333b02ad83d8ae5274415`.

[Direct 65](prelock-65.log) · [Direct 38](prelock-38.log) · [Direct 48](prelock-48.log) · [Post-lock repair](postlock-65.log) · [Comparison](comparison.json).

## Reproduce

Use the [R18 environment](../../round18/full/EIGHTEENTH_PLANE.md), pinned `eighteenth-direct.npz` (`b646f367aac73b0650b538fe50c9f66a7e31b85697921f17f632b00e96536f4b`) as `EIGHTEEN`, the unmodified reference files, and an empty output directory. Set `FCIDUMP` to the hydrated reference with SHA-256 `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 MALLOC_ARENA_MAX=2
HERE="$P/research/round19/full"
PREV="$P/research/round18/full"
R4="$P/research/round4"
export PYTHONPATH="$HERE:$PREV:$PYTHONPATH"
for left in 65 38 48; do
  python "$HERE/prelock.py" "$EIGHTEEN" "$HERE/start.json" \
      "$OUT/prelock-$left.npz" --left "$left" > "$OUT/prelock-$left.log"
done
python "$HERE/postlock.py" "$OUT/prelock-65.npz" "$OUT/prelock-65.log" \
    "$OUT/repaired-65.npz" --steps 32 > "$OUT/postlock-65.log"
python "$HERE/summarize.py" "$OUT" > "$OUT/comparison.json"
python "$PREV/disjoint_capacity.py" "$HERE/start.json" > "$OUT/disjoint-capacity.json"
python "$R4/precision/prefix_dfs.py" "$OUT/repaired-65.npz" "$OUT/nineteenth" \
    --brot 10 --batch-size 5 --low-width 6 --bank-bits 5 --compress-output
python "$P/check_words.py" "$OUT/nineteenth"
python -m dfthcsos.verify "$OUT/nineteenth" > "$OUT/nineteenth-official.json"
python "$HERE/audit_nineteenth.py" "$EIGHTEEN" "$OUT/nineteenth/submission.npz" \
    "$FCIDUMP" "$OUT/nineteenth-official.json"
```
