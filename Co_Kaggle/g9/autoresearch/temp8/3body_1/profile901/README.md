# n901: sharing a tile shows no advantage on these ten fixed matches

No new LP, layout or score. The static inequalities reject the **same
three pairings in each arm**. Seven per arm remain unresolved. No shared
tile has a single translation helping all four signed directions, but
that observation alone excludes **no** joint layout.

| Shared-tile ID | Shared double | Fixed disjoint control |
|---|---:|---:|
| 11 | ≤.08770 of required root payment | ≤.85283 |
| 283 | ≤.82125 of required root payment | needs ≥.14055 movement |
| 802 | needs ≥.14580 movement | needs ≥.14580 movement |

The per-coordinate limit is .125. The results only concern these
assignments at W=30.50220, under the archived directions, center limits,
±.004 rad yaw and mandatory walls. They are **not** tests of arbitrary
separating axes. No expansion to other pairs.

## Frozen input and scope

The parent extracted edges.json from the original ipm901 evidence.
It contains no centers. The ten shared doubles changed two pairs to
native options. Each pair alone fails saved cuts; together they passed
the old capacity tests. The ten distinct disjoint controls from 808
such non-sharing native doubles were already matched greedily on edge
gaps, signed normals, root loads and capacity/headroom. The stored
distances are descriptive. Tile 411 is a poor match (1.92424 vs at
most .07726 elsewhere): its second edge has zero root load while
the control uses 846061224. Removing it gives 3/9 blocked in both
arms. Some individual edges recur, so these are not independent trials.

This replay takes the parent extraction, native identities and
singleton failures as premises, not a reconstruction of the census.
The source is ipm901/sealed/real.json.gz, SHA256
fcefeae7b6645fa317e8e9234deb396683c927012c4f7919366bbac14bf59ecd.
Use root.D_star / model.denominator = 87518088.190033857185567920154848056,
and the unnormalized lifted root loads from edges.json, not raw solver
multipliers. See the prior ipm901 and weighted901 audits for the
integer certificate with Taylor remainders.

## Two necessary tests

Write u,v for the old and new signed normals, g,h for the corresponding
original gaps (positive means separated), d for displacement of endpoint
one minus displacement of endpoint two. The actual old deficit m is the
old support sum minus the old-normal center projection at the proposed
endpoint. In this fixed library both old directions must fail: if one
still separated, that same endpoint would meet a singleton already
excluded by the archived cuts.

1. Consequently −u·d ≥ g−P and v·d ≥ −h−Q. Add any nonempty subset of
   the four inequalities for two pairs. Combine coefficients on a
   shared tile **before** summing absolute values. A positive RHS
   divided by this norm lower-bounds the maximum absolute displacement.
2. Necessarily m ≤ −g−u·d+P and m ≤ h−g+(v−u)·d+B. The second follows
   by subtracting the nonpositive new deficit. For each of the four
   choices of one bound per edge sum them with the stored root loads,
   combine coefficients and bound by constant plus .125 times the
   coefficient 1-norm. Each result must reach the root demand: at every
   actual endpoint, each original relaxed linear row deficit is bounded
   above by its true maximum-corner deficit, all unchanged rows have
   nonpositive deficit, and changed rows have nonnegative weights
   summing to the indicated load. A negative upper value signals a
   contradiction, not negative physical compression.

P=.0040001 and Q=.0020001. Per square, the unit-normal support is
f(a)=(|cos a|+|sin a|)/2 at relative angle a, with slope magnitude
≤.5, including a Lipschitz bound at cusps. Each rotation changes it by
at most .002. The new native owner's support cannot decrease from its
axis minimum. For B use .0000001 on an exact quarter-turn because the
two supports always coincide, and P otherwise: on the new owner, the
change in old-minus-new support is nonpositive up to rounding. Indeed,
f(t+r)−f(t)≤f(r)−f(0): reduce r by symmetry to [0,π/4], use concavity
on [0,π/2] for non-wrapping increments, and f(t+r)≤f(r), f(t)≥f(0)
when wrapping. Apply this with r the yaw; the other square can increase
the difference by at most .004. Component rounding to 10⁻¹⁰ on native
directions changes a corner support by <10⁻⁹; even eight such errors
and 10⁻¹² intercept rounding per support are below the 10⁻⁷ padding.
The tests grant favorable yaw and ignore other obstructions. Passing
them is not a feasibility claim.

## Translation signature only

Orient each normal toward the shared tile. A translation strictly
reducing both old gaps and increasing both new gaps exists exactly if
−u₁,+v₁,−u₂,+v₂ lie in one open semicircle. The exact cross-product
test finds 0/10. Each control pair can choose a separate favorable
direction on one endpoint, 10/10; that is easier by construction.
Neither rotations nor other endpoints nor retained loads are tested
by this signature. It is not a rejection rule.

Run `sha256sum -c checksums.txt && python -B check.py | cmp - receipt.json`.
Thresholds are compared using fractions of stored decimals; displayed
values are rounded afterward.
