# Round 26 champion: E1 still passes, E2 down to 0.177666 Ha

The fixed FeMoCo R33/B59/C28 seven-bit champion extends the new
curvature-scaled geometry optimizer from [the profile lane](../profile/README.md).
The faster first pass reached **0.204249 Ha**, versus the original
matched profile **0.222637 Ha** and the unscaled same-proposal
control **0.221642 Ha**. A 75-step continuation gave **0.177666384
Ha**, versus **0.203768179 Ha** with frozen orbitals (12.81% lower)
and **0.238668829 Ha** for the prior round's champion (25.56% lower).
The final fixed orbital span still imposes a **0.065115 Ha** lower
bound, so changing only coefficients on these orbitals cannot close
E2 to 0.020 Ha.

Retain the exact 1,947 two-body angle rows and all their coefficients
when transferring the winning one-body solver to the physical chart.
Twelve alternating lattice and offset sweeps yielded
**E1 0.016916591 Ha** on the unchanged word kernel, in the same archive
as E2 **0.177666384 Ha**. Native E1 offsets and the first 76 word rows
are the only arrays varied in this transfer. The fixed organizer
shifts, Givens chart and two-body arrays were checked byte-for-byte.

The exactly emitted lookup passed **245,760 dirty, padding, XOR and undo
checks**, requiring **9,248 forward Toffolis**, **25,475 total**,
scored **Q391**, peak ANGLE **Q120**. Effective normalization was
**59.071727427**. The pre-rejection product is **588,397,232.17**,
or **5.702949× before chemistry rejection**, approximately **14.9%**
under the first-rung budget. Only E2 fails the acceptance accuracy
conditions. No full official acceptance and no new verified score
are claimed.

## Exact replay
Use the original hydrated FeMoCo material and the same official
imports and single-thread environment as in R25 and R26. Use the
normalized 75-step chart with SHA
`20dbb280d9ad5a1ae6a804ee1e531991febbf5d6afc26eb535a010575695543d`.

```sh
bash transfer_e1.sh "$NORMALIZED_R26" 10100000 "$OUT/joint"
```

[Exact score-component audit](exact.json) · [Lookup replay](lookup.json) ·
[Frozen-array and artifact hashes](manifest.json) · [E1 trace](polish.json).
