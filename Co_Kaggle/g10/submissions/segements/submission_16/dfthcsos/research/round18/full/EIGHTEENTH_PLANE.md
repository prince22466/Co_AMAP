# Round 18: bounded full-size continuation

This branch is separate from the compact 30× work. It retains the fixed FeMoCo molecule, source FCIDUMP, shift matrix, beta_1, tree, rank shape, ten-bit chart, batch layout, and unchanged official score and accuracy checks. Only the angle words and associated decoded two-body orbitals are candidates for change.

Start with Round 17's official best (17 complete and 11 partial angle-column locks). Compare adding a new disjoint pair against upgrading an existing partial pair, both without a repair and at the same chemistry-repaired checkpoint. The two-body repair increases the budget from 26 to **40** chemistry-only steps versus Round 17; candidate selection still favors lower static score subject to the 19.9 mHa pre-extension repair cap, so it need not select the final repair iterate. Then run the unchanged 26-step one-body polish. Exhaust all distinct proposals within each branch's 48-proposal ceiling. All branches use the same gradient/curvature proposal family, four one-body weights, exact chemistry gates and resource tally.

## Reproduce

Follow the unchanged [Round 17 setup](../../round17/full/SEVENTEENTH_PLANE.md). Set `SEVENTEEN` to its `seventeenth-direct.npz`:
`c8767f647a7db011ebb5e705064610443c2ec923e4e736461daa6c47be23901a`.
Use the hydrated FCIDUMP with SHA-256 `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd`, unmodified verifier, and an empty scratch output directory. Low thread counts and the allocator do not change official options.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 MALLOC_ARENA_MAX=2
HERE="$P/research/round18/full"
R4="$P/research/round4"
R6="$P/research/round6"
export PYTHONPATH="$HERE:$R6/look:$PYTHONPATH"

for mode in disjoint upgrade; do
  python "$HERE/compare_planes.py" "$SEVENTEEN" "$HERE/start.json" \
      "$OUT/direct-$mode.npz" --mode "$mode" > "$OUT/direct-$mode.log"
done
python "$HERE/repair_eighteenth.py" "$SEVENTEEN" "$HERE/start.json" \
       "$OUT/repair.npz" --steps 40 --repair-steps 40 > "$OUT/repair.log"
tail -1 "$OUT/repair.log" > "$OUT/repair.json"
python "$R6/look/repair_h1.py" "$OUT/repair.npz" "$OUT/repair.json" \
       "$OUT/repair-h1.npz" --steps 26 > "$OUT/repair-h1.log"
for mode in disjoint upgrade; do
  python "$HERE/compare_planes.py" "$OUT/repair-h1.npz" "$OUT/repair-h1.log" \
      "$OUT/repaired-$mode.npz" --mode "$mode" > "$OUT/repaired-$mode.log"
done
python "$HERE/pick_candidate.py" "$OUT"/{direct,repaired}-{disjoint,upgrade}.log \
       > "$OUT/comparison.json"
python "$HERE/disjoint_capacity.py" "$HERE/start.json" > "$OUT/disjoint-capacity.json"
# Set WINNER to the selected archive under OUT from comparison.json.
python "$R4/precision/prefix_dfs.py" "$WINNER" "$OUT/eighteenth" \
       --brot 10 --batch-size 5 --low-width 6 --bank-bits 5 --compress-output
python "$P/check_words.py" "$OUT/eighteenth"
python -m dfthcsos.verify "$OUT/eighteenth" > "$OUT/eighteenth-official.json"
python "$HERE/audit_eighteenth.py" "$SEVENTEEN" "$OUT/eighteenth/submission.npz" \
       "$FCIDUMP" "$OUT/eighteenth-official.json"
```

[Direct disjoint](direct-disjoint.log) · [Direct upgrade](direct-upgrade.log) ·
[Two-body repair](repair.log) · [One-body repair](repair-h1.log) ·
[Repaired disjoint](repaired-disjoint.log) · [Repaired upgrade](repaired-upgrade.log) ·
[Exact word-screen comparison](comparison.json).

## Endpoint capacity

Before chemistry, the five endpoint-disjoint choices have a maximum matching of four.
In the three-edge chain `[38,43], [43,48], [48,53]`, choosing the middle
pair `[43,48]` blocks both outer pairs and leaves only three total possible
extensions on this fixed graph rather than four. The other four initial
choices retain the maximum. This is a geometric upper bound for
this exact offset and existing lock set, not a chemistry-feasible count.
Upgrades do not free endpoints and are separate. See the [matching receipt](disjoint-capacity.json).

## Results before circuit verification

| Arm | Candidate pairs | Unique word trials | Exact word passes | Lowest E2 (mHa) |
|--|--:|--:|--:|--:|
| Unrepaired disjoint | 5 | 10 | 0 | 20.065889 |
| Unrepaired upgrade | 11 | 19 | 0 | 20.139887 |
| Repaired disjoint | 5 | 10 | 2 | 19.975772 |
| Repaired upgrade | 11 | 17 | 0 | 20.047101 |

The two-body repair selected its 13th step, decreasing E2 from 19.987407 to
19.893988 mHa at unchanged lookup count. Its step-40 E2 was even lower
(19.806677 mHa), but its effective normalization and modeled cost rose;
it was not used for either repaired arm. One-body polish reduced E1
to 6.656918 mHa. Both passing proposals use [32,37]. The lowest-cost one
has E2 19.975838 mHa and E1 12.874632 mHa. The chosen SHA-256 is
`b646f367aac73b0650b538fe50c9f66a7e31b85697921f17f632b00e96536f4b`.
It saves 32 forward Toffolis, retains all 11 partial locks, and reaches
18 complete locks. Because [32,37] is not the middle edge, three endpoint-
disjoint additions remain geometrically possible.

Only ANGLE 7 changes in measured static counts (1,490→1,458 forward
Toffolis). [Measured counts](eighteenth-counts.log) ·
[Independent exact dirty/padded XOR and undo](eighteenth-dirty.log)
(491,520 applications) · [Manifest](eighteenth-manifest.json).

The remaining new disjoint choices are [38,43], [43,48], [48,53], and
[65,70]. If a later round explores the near-miss partial [22,27], a
distinct experiment is to impose its complete lock first, then repair
chemistry without relaxing that lock, versus the repair-before-lock
ordering here. No post-lock repair result is claimed in this round.

The nearest unrewarded disjoint alternative was [65,70] at **20.000839
mHa** after repair, only 0.000839 mHa above the chemistry cutoff. This
was measured on the shared Round 17-derived repaired checkpoint, so it
does not establish the margin on the new Round 18 archive.

## Full official verification

| Measurement | Round 17 | Round 18 |
|--|--:|--:|
| Verified cost | 1,816,550,352.9351428 | **1,814,709,651.6649196** |
| Cost ratio vs unchanged S14 | 1.84723731048× | **1.84911100530×** |
| Official default shots | 254,464 | 254,464 |
| Forward ANGLE Toffolis | 22,755 | **22,723** |
| Scored Toffolis | 53,990 | **53,926** |
| Scored Q / peak ANGLE Q | 681 / 126 | 681 / 126 |

The unchanged official verifier passed all **254,464 default shots**.
Raw Λ = 298.521090, E_gap = 4.118364 Ha and λeff = 49.415345.
E2 leaves **0.024162 mHa** of chemistry margin. The cost is **0.101329%
lower** than Round 17 and **16.2240× over the 30× ceiling**. The official
canonical submission digest is
`7372ff4f2cbbf96a6976bcc9f82688ad96762b8657ab2f5d7f14916e965fee71`.
The FeMoCo archive byte audit finds only U and angle_words changed,
with 76 one-body and 2,159 two-body word rows changed from Round 17.
It independently checks score arithmetic and fixed arrays, not a second
official shots replay. The zero-ANGLE conditional floor on this fixed
stack remains **264.416M**, 2.364× over target.

[Official receipt](eighteenth-official.json) · [Byte and score audit](eighteenth-audit.json).
