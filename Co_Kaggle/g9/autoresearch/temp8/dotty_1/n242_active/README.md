# n242 all-free full-square active separator branches

Source is only the owned pinned S13 n241 layout, exact side **15.987117095150254** through all four parser routes. Screen separated inlet locations at side 15.99995 by exact support geometry. The three passed inlets admit frozen entrant sides .7004670, .6554791, .6605968 (local samples/refinement, not global caps). A fourth at .600089 fails the .64 initiation gate. Once seeded, the candidate entrant is a **full unit from the first optimization step**. No growing/shrinking tile, module transfer, donor crop, or outside coordinates.

The two tilted banks and the axis material nominate near-contact pairs with an alternative usable signed SAT separating face. Temporarily drive those signed supports via analytic gradients, switch the active sets across stages, then release all poses. A genuine event means its selected new face separates and the old signed face fails; neither intermediate motion nor an event alone claims legal packing. The no-force comparator uses identical inlet, full-size pieces, widths and optimization budgets. Both tilted banks and the axis family contribute 3–4 paired branch constraints each per active phase. The analytical signed-gap directional derivative agrees with finite differences to 3.74e-10.

| Inlet | Exact active n242 | Matched no-force n242 |
|---|---:|---:|
| 0 | 16.048349037940820 | 16.058389516136085 |
| 1 | 16.055760771702275 | 16.072713568721916 |
| 2 | 16.032437342672118 | 16.032445543869170 |

The active arm wins all three, but its narrowest result is only 8.20e-6 better than the matched comparator. Independent polygon chord peaks for that endpoint are **16.0029601524 / 16.0314087631**. A 16-tile common central chord on the second axis provably survives independent center-component displacements smaller than **.444267449** if each bearing changes by at most .10 rad. Thus this basin cannot be made sub-16 by precision work. This is a motion-neighborhood obstruction, not global infeasibility.

Inlet 0's active 16.048349 endpoint contains no 16-flat-core, so a separate bounded exact-acceptance ladder compares the same released parent at each branch round and rejects any core return. The only postcheck advance came from the control, to **16.045676576627187**; both axes retain flat depth 15, with explicit true polygon peaks **16.0452664316 / 15.9877468945**. After six stale rounds stop. Several active variants recreated a 16-core. Exact coordinates matter: eliminating flat-core overlap alone did not remove the remaining overloaded full polygon chord.

All **24** saved new, full-unit n242 CSVs pass Decimal, Python float repr, pandas round-trip, and pandas default parse-and-save from the actual archived bytes. None is below 16. No score gain, n242 offer or upload. Retire this active branch and unlocked ladder unless new independently justified material appears.

## Replay

From the G9 project root:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
A=n242_active_replay
M=autoresearch.temp8.dotty_1.n242_active
python -Wignore -m "$M.active" submissions/submission_13.csv "$A/run"
python -Wignore -m "$M.ladder" "$A/run/inlet0_active_242.csv" "$A/ladder_run"
python -Wignore -m "$M.audit" "$A" "$A/projection_audit"
for x in run ladder_run; do
  python -Wignore -m autoresearch.temp8.dotty_1.target318.witness_audit "$A/$x"
done
```

Measured 9.239s main and 6.042s acceptance ladder wall, using at most two workers. Generated `shear.so` is used exclusively as a true-square zero-shear evaluator and need not be archived. Main `run/receipt.json` SHA-256 `384afc83443f6f31c9f19d0c79e5ac2711e5ea1529fd391501eb349293e8ffcd`; ladder `1d2324c892964dc3b97812358571e321c32a8fd135a8fb2e1cdda3cc3506b5f6`. Projection audit `8c046fc1cf6f3fb6a01b66fea839e6ef721966ba8231ec869acd50a443a8f493`; saved-byte audits `9dea4724ec0dc2d03055d023b35f2975a6b695920003ebed4f676c17cd335265` and `83e3a00f9db344c04470c0cd8dbd26daac6831548ad3df979dc23b9e5f8c1cde`.

Large JSON reports are archived as `*.json.gz`; decompress with `gzip -dk` or regenerate with the replay commands.
