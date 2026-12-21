# Round 17: compare disjoint extension and partial upgrade

This is bounded high-rank compiler work for the fixed FeMoCo molecule, not a compact 30× candidate. All arms retain the pinned molecular inputs, shift matrix, beta_1, tree, rank shape, ten-bit chart, batch layout, and checker. Only angle words and associated decoded two-body orbitals can change.

Start with Round 16's verified archive and shared lock set: sixteen complete and eleven remaining partial planes. At each of two shared checkpoints (before and after lock-preserving chemistry repair), compare both ways to add a complete plane:

* **Disjoint:** a new column pair `[i,i+5]` with zero overlap with any existing lock.
* **Upgrade:** promote an existing partial pair. Its original partial condition is checked even after it becomes a complete lock, along with all unaffected locks.

Both modes use the same gradient / curvature proposal rule, four nominal one-body weights, the exact 20 mHa word gate, and all distinct parity targets (up to 48 per arm). No early stop, so the ranking is not affected by which acceptable candidate is first. Targets depend on the checkpoint, so this is not an identical-words test across the repair intervention. Only the single best modeled genuine gain versus Round 16 proceeds to official verification.

## Reproduce

Follow the unchanged [Round 16 setup](../../round16/full/SIXTEENTH_PLANE.md). Set `SIXTEEN` to its `sixteenth-direct.npz`:
`f2c7a70070f725f5894fbc03723899acebb0564de177f213fd304919f637d2e6`.
Use the same hydrated FCIDUMP (`e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd`) and a new scratch output directory. Low thread counts and the allocator do not change any default verifier setting.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 MALLOC_ARENA_MAX=2
HERE="$P/research/round17/full"
R4="$P/research/round4"
R6="$P/research/round6"
export PYTHONPATH="$HERE:$R6/look:$PYTHONPATH"

for mode in disjoint upgrade; do
  python "$HERE/compare_planes.py" "$SIXTEEN" "$HERE/start.json" \
      "$OUT/direct-$mode.npz" --mode "$mode" > "$OUT/direct-$mode.log"
done
python "$HERE/repair_seventeenth.py" "$SIXTEEN" "$HERE/start.json" \
       "$OUT/repair.npz" --steps 26 --repair-steps 26 > "$OUT/repair.log"
tail -1 "$OUT/repair.log" > "$OUT/repair.json"
python "$R6/look/repair_h1.py" "$OUT/repair.npz" "$OUT/repair.json" \
       "$OUT/repair-h1.npz" --steps 26 > "$OUT/repair-h1.log"
for mode in disjoint upgrade; do
  python "$HERE/compare_planes.py" "$OUT/repair-h1.npz" "$OUT/repair-h1.log" \
      "$OUT/repaired-$mode.npz" --mode "$mode" > "$OUT/repaired-$mode.log"
done
python "$HERE/pick_candidate.py" "$OUT"/{direct,repaired}-{disjoint,upgrade}.log \
       > "$OUT/comparison.json"
# Set WINNER to the selected archive under OUT from comparison.json.
python "$R4/precision/prefix_dfs.py" "$WINNER" "$OUT/seventeenth" \
       --brot 10 --batch-size 5 --low-width 6 --bank-bits 5 --compress-output
python "$P/check_words.py" "$OUT/seventeenth"
python -m dfthcsos.verify "$OUT/seventeenth" > "$OUT/seventeenth-official.json"
python "$HERE/audit_seventeenth.py" "$SIXTEEN" "$OUT/seventeenth/submission.npz" \
       "$FCIDUMP" "$OUT/seventeenth-official.json"
```

[Direct disjoint](direct-disjoint.log) · [Direct upgrade](direct-upgrade.log) ·
[Two-body repair](repair.log) · [One-body repair](repair-h1.log) ·
[Repaired disjoint](repaired-disjoint.log) · [Repaired upgrade](repaired-upgrade.log) ·
[Word-screen comparison](comparison.json).

## Results before circuit verification

| Arm | Candidate pairs | Unique word trials | Exact word passes | Lowest E2 (mHa) |
|--|--:|--:|--:|--:|
| Unrepaired disjoint | 7 | 16 | 0 | 20.010013 |
| Unrepaired upgrade | 11 | 20 | 0 | 20.070494 |
| Repaired disjoint | 7 | 16 | 7 | 19.964162 |
| Repaired upgrade | 11 | 20 | 0 | 20.029699 |

The lock-preserving repair selected its seventh step, changing E2 from 19.912951 to 19.869653 mHa and reducing λeff at unchanged lookup count. One-body polish reduced E1 to 6.666090 mHa. The repaired disjoint arm passes on three distinct column pairs: [32,37], [65,70], and [26,31]. The cheapest passes on [26,31] at 19.987407 mHa E2 and 13.802434 mHa E1; it is not the candidate with the lowest E2. [65,70] came within 0.00121% on the static score and had 0.005976 mHa more E2 margin. No upgrade candidate reaches the chemistry gate in this controlled round, although Round 16 showed that such upgrades can work on a different starting checkpoint.

The selected derived archive digest is
`c8767f647a7db011ebb5e705064610443c2ec923e4e736461daa6c47be23901a`.
It saves 32 forward Toffolis in ANGLE 6 (1,553 → 1,521), retains all 11 partial locks, and has 17 complete locks. The count was checked on emitted circuits, and every padded address passed the independent XOR/undo replay.

[Measured counts](seventeenth-counts.log) · [Independent full dirty-word
and undo exhaust](seventeenth-dirty.log) (491,520 applications, including
padding) · [Emitted bytes](seventeenth-manifest.json).

## Full official verification

| Measurement | Round 16 | Round 17 |
|--|--:|--:|
| Verified cost | 1,818,742,816.4349253 | **1,816,550,352.9351428** |
| Cost ratio vs unchanged S14 | 1.84501049736× | **1.84723731048×** |
| Official default shots | 254,464 | 254,464 |
| Forward ANGLE Toffolis | 22,787 | **22,755** |
| Scored Toffolis | 54,054 | **53,990** |
| Scored Q / peak ANGLE Q | 681 / 126 | 681 / 126 |

The unchanged official verifier passed all **254,464 default shots**.
Raw Λ = 298.519681, E_gap = 4.116955 Ha and λeff = 49.406831.
E2 leaves **0.012593 mHa** of chemistry margin. The verified score
is **0.120548% lower** than Round 16 and **16.2405× over the 30× ceiling**.
Canonical verifier digest is
`f3e7fd680570f51602eca1ce6ba965e55ddeb7940526dc79fd19faee02cc617e`.
The FeMoCo archive byte audit finds only U and angle_words changed,
with 76 one-body and 2,076 two-body word rows changed from Round 16.
This audit is not a second official replay.

For the next round, only five endpoint-disjoint candidate edges remain
relative to the retained locks: [32,37], [38,43], [43,48], [48,53], [65,70].
They can supply at most four mutually disjoint extensions before chemistry
or cost is considered. Eleven partial upgrades remain possible to test,
but none qualified in this round even after repair.

[Official receipt](seventeenth-official.json) · [Byte and score audit](seventeenth-audit.json).
