# R29 B69/C24 metric continuation and word/lookup replay

The first full-width profiling pass lowers exact E2 to **0.117533469 Ha**
versus **0.128444459 Ha** in the matched frozen refit. This is a fixed R/B/C
and bit width, not a broader lookup. Its unrestricted packed span has
error floor **0.033668561 Ha**; the independent multiple-cut witness
strengthens it to **0.054319342 Ha**. The optimistic extension quota still
requires **50** additional ideal directions. For 49, even the relaxed
lower bound is **0.020038886 Ha**. Those bounds apply to frozen geometry,
not to the jointly reprofiled continuation.

The normalized chart starts with E1 0.101442008 Ha. Ten exact lattice/offset
stages reach **0.019584747 Ha**, passing 0.020 Ha without changing any
two-body word, coefficient, or the tree. The actual emitted circuit has
**11,115 T/pass**, **29,485 total T**,
ANGLE peak **Q122**, scored **Q409** and passes
**491,520** isolated dirty/padding/XOR/undo checks. With effective
normalization **57.238047835** this costs **690.254511M** before
rejection. E2 fails; no full official acceptance is claimed.

Use the [profile results](../profile/README.md) to reproduce the normalized
chart SHA `fad5cfe4a56888bb19d4c2b2655199e9ea9c250827fbcfb4242fa3a7a704b9f6`,
and [qualify_wide.sh](../controls/qualify_wide.sh) with the R28 oriented compiler
and R25 E1 routine on the same import path. The exact final archive SHA is
`5b977f93f8a755ea19cfab65e3c3344cfa6aa452ac7f6957e758aaa3693fd7cf`.

[Exact receipt](exact.json) · [Frozen invariants](manifest.json) ·
[E1 trace](polish.json) · [Fixed-group witness](../controls/metric-multicut.json) ·
[Extension quota](../controls/metric-quota.json).

## Exact same-word cost refinement

The [orthogonal control](../controls/CONTROLS.md) transfers to this new chart.
The unchanged emitted lookup and E1/E2/gap are held fixed. The official word
kernel after rotation gives effective normalization **55.838307359**,
and measured pre-rejection cost **673.374529M**. That is
**4.983259× pre-rejection only**, and
2.64% under the target envelope.
The resulting archive SHA is `6fe8f37ec645367e26ee02952c65aeb24dc9bb217590b9ace3e7e3c6d79d571b`.
[Same-word rotation receipt](rotation.json).
