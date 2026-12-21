# Append-only FeMoCo expansion quota

Retain every exact physically decoded R26 packed orbital row and give
the relaxation arbitrary additional directions, arbitrary coefficients,
and unlimited cross-group interaction. If U is the retained span and V
its orthogonal complement, C=VᵀHU and D=VᵀHV, the squared error after
adding a projection P of rank k is at least the tail after the top k
eigenvalues of 2CCᵀ+D². In fact the exact relaxed error on projection
P equals its trace-tail of that joint matrix plus the nonnegative
||P D (I−P)||² term. The script cross-checks this identity, containment,
and an independent 3×3 positive semidefinite toy. Full QR retains any
extra numerical directions, which only relaxes the screen. Numerical
values include an explicit arithmetic slack.

| Retained physical chart | Extra 59 rows (lower bound) | Minimum ideal dimensions | Extra 118 rows (lower bound) |
|---|---:|---:|---:|
| R26 joint champion R33/B59 | 0.030407 Ha | 108 | 0.018321 Ha |
| R26 expanded margin R35/B59 | 0.027909 Ha | 94 | 0.016009 Ha |

The competitor chemistry gate is 0.020 Ha. One 59-row appended group is
insufficient on either retained chart, even with no physical or
coefficient constraints. Two groups are **not ruled out** by this
optimistic lower bound. Giving R33 exactly 108 *idealized* arbitrary
directions and projecting onto the chosen expanded space gives
0.019947 Ha in this different relaxed problem, **not an attainable
FeMoCo circuit claim**.

Choosing actual seven-bit physical rays from the top joint residual
eigenmatrices, R19 donor pool, or their union is much weaker: the best
tested 118-row union leaves **0.049902 Ha** even with arbitrary
cross-group coefficients (177 rows leave **0.045191 Ha**). This is
a measured result for these greedy dictionaries only, not a bound for
all physical two-group expansions. An actual cheap expansion must
either design substantially better physical rays or also move some
retained orbitals; simply appending an untuned donor group will not do.
A related next experiment is optimize the span objective directly over
new physical rows before spending resources on group fitting; a current
union lower bound cannot decide that result.

```sh
python extension_quota.py "$S14" extension-quota.json "$R33" "$R35"
python pool_screen.py "$S14" "$R33" "$R19" pool-screen-full.json
```

[Append quota receipt](extension-quota.json) · [Measured pool screen](pool-screen.json).

This was also repeated on two actual late R27 candidate charts.
The **same frozen-span relaxed** quota is still **101** additional ideal
directions for the 0.151445 Ha R33 candidate, and **73** for the E1-pass
0.158447 Ha R38 expansion. Adding 59 directions gives lower bounds
**0.028248 Ha** and **0.022630 Ha** respectively. The new, larger chart
gets closer, but a one-group-only append is not yet a route to the gate.
Neither projection floor substitutes for actual grouped molecular error.
[Updated R27 quota](r27-extension-quota.json).

The final stacked **0.147566 Ha** R33 champion independently gives
the same **101-direction** quota and **0.028248 Ha** lower bound for
59 added directions. Its smaller actual E2 came largely from within
the fixed-size span and did not make one-group append-only
capacity sufficient. [Final champion quota](final-r33-quota.json).
