# Round 28 same-width control: exact two-body retraction, then E1 independently

Starting from the R27 exact stacked profile, the 115-step reverse-order
metric arm gives **E2 0.141507531 Ha**, versus a matched fixed-geometry
**0.147414603 Ha**. It is an incremental validation at the existing R33/B59/C28
width, distinct from the width and paired-profile experiments. Use fresh E1
after the new geometry, not transported old words. The normalized input had
E1 0.103993458 Ha; the unchanged word kernel gives **E1 0.017466314 Ha** after
11 lattice/offset stages, with E2 held. E1 passes, E2 fails; this is not an
official score. Every two-body angle word and chemistry coefficient remains
unchanged during transfer.

Reproduce the starting physical chart via the [profile run](../profile/README.md),
SHA-256 `a878d1f65d7db62cac3ea521b2af370bcba3d113526722e81d158047d7ef3952`,
then use the existing R26 [transfer script](../../round26/transfer_e1.sh):

```sh
bash transfer_e1.sh "$NORMALIZED_R28_METRIC" 10300000 "$OUT/joint"
python freeze_e1_audit.py "$NORMALIZED_R28_METRIC" "$OUT/joint/polished/alternating.npz" "$OUT/joint/lookup" manifest.json
```

The exact emitted circuit passed **245,760** isolated
dirty/padding/XOR/undo checks. Forward lookup is **9,334 T**,
total cost factors **25,647 T**, scored **Q391**,
peak ANGLE **Q120**, effective normalization
**58.215408129**. That gives **583.782774M**
(**5.748028× pre-rejection only**), under the 691.621M rung.
The verified score remains 1.851791×. No official acceptance is claimed.

[Exact resource and word audit](exact.json) · [Lookup replay](lookup.json) ·
[Frozen invariants and lookup hashes](manifest.json) · [E1 trace](polish.json).
