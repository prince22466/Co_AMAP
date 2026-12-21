# Recover resource headroom on the unchanged R25 two-body geometry

Take the R25 joint candidate (E1 0.016992658 Ha; E2 0.238668829 Ha)
and leave all angle words, the two-body coefficients, and organizer
shifts unchanged. Only refit the native physical offset with an E1
bound of 0.0192 Ha. The same decoded chart still **passes E1 at
0.019168835 Ha** and still **fails E2 at 0.238668829 Ha**. The unchanged
shape, newly emitted exact lookup, and actual physical normalization
now yield **571.087356M**, equivalent to **5.875808× before rejection**,
instead of 594.826745M. Exact lookup passed **245,760** dirty XOR,
padding and undo checks. The cost reduction is data-derived and
does not count as a verified score.

Run the Round 25 one-body lane's `margin.py` between the R25 joint
candidate and its profiled2 normalization input, with
`--target-E1 .0192`. Reprice, emit, and audit using the prior
`price_polished.py` and wide `emit_check.py`.
[Physical offset fit](fit.json) · [Unchanged word-kernel and exact resource audit](exact.json) ·
[Lookup replay](lookup.json).
