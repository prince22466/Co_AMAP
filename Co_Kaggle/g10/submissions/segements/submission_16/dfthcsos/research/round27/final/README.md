# Round 27 champion: 0.147566 Ha two-body error, one-body still passes

The same-shape legacy profile, the reverse-order 114-step pass, and
the final independent exact-neighbor pass successively reduced R26's
**0.177666384 Ha** E2 to **0.160851475**, **0.151444902**, and
**0.147566154 Ha**. The first longer-stage frozen geometry was
0.160438319; the final matched frozen arm was **0.151120968 Ha**
(the resulting exact-neighbor fit is 2.35% lower). The resulting union-span floor is **0.054086623 Ha**,
so changing coefficients alone on the resulting geometry cannot satisfy
the immutable 0.020 Ha E2 gate.

On the physically normalized final geometry, regenerate E1 from the
actual seven-bit one-body words and fit native shifts. Verified by the
unchanged word kernel on the same candidate: **E1 0.017337864 Ha
passes**, **E2 0.147566154 Ha fails**. All 1,947 two-body angle rows and
their chemistry coefficients remained identical to the normalized
input throughout E1 transfer. See the frozen-array and hash manifest.

Exact re-emission passes all **245,760 dirty/padding/XOR/undo** checks.
**9,338 forward Toffolis**, **25,655 total Toffolis**, peak ANGLE
**Q120**, scored **Q391**, and effective normalization
**58.651603219**. Actual pre-rejection cost **588,340,390.31**,
equivalent to **5.703500× only before E2 rejection**, 14.93% under
the first-rung budget. No official acceptance result is claimed;
fully verified best remains 1.851791×.

## Reproduce

Use the normalized stacked chart SHA
`1402ce426861cc558dd1d6af30afafb91eb4d03e7e0a679702fc9e5061cf6078`.
The [profile lane](../profile/README.md) records the profiled,
neighbor and normalization recipes. The root's [reverse continuation](../reverse/README.md)
was the input to the final one-pass neighbor fit.

```sh
bash transfer_e1.sh "$NORMALIZED_R27" 10300000 "$OUT/joint"
```

[Measured exact audit](exact.json) · [Lookup replay](lookup.json) ·
[Frozen arrays and per-circuit hashes](manifest.json) · [E1 trace](polish.json).
