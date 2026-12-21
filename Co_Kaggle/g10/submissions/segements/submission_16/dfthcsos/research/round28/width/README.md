# Exact B69/C24 joint diagnostic

This is the strongest R28 two-body fit that also passes E1 and the 4.851791×
cost envelope. It is not a qualifying submission. Use the same decoded
R33/B69 b7 geometry and refit only C to 24 as described in
[the matched cap test](../diagnostics/WIDTH.md).

| Check | Exact result |
|---|---:|
| One-body error (gate 0.020 Ha) | **0.019305439 Ha, PASS** |
| Two-body error (gate 0.020 Ha) | **0.128571943 Ha, FAIL** |
| E2 reduction vs R27's joint diagnostic | **12.87%** |
| Raw Lambda / gap / effective normalization | 345.881954738 / 4.803017949 / 57.441148077 |
| ANGLE forward Toffoli / total Toffoli | 11,070 / 29,395 |
| Peak ANGLE qubits / scored qubits | 122 / 409 |
| Dirty/padded XOR/undo checks | **491,520 passed** |
| Pre-rejection arithmetic cost | **690,589,362.02** |
| Headroom vs 691,620,776.85 | 1,031,414.83 (0.149%) |
| S14-equivalent pre-rejection ratio only | **4.859037×** |

On the pinned normalized chart, E1 starts at 0.101412 Ha. Eleven
alternating lattice/offset stages reduce E1 to 0.019305 Ha without changing
any of the 2,277 two-body rows, their coefficients, or the tree. The score
kernel and resource API audit the actual emitted lookup. No full official
verification is claimed for a known E2 fail; current accepted best is still
**1.851791×**.

## Reproduce

On the exact `c24.npz` output from the matched cap test, invoke R26
[`normalize_light.py`](../../round26/profile/normalize_light.py) with
its local receipt and arm `c24`. The output physical chart has SHA-256
`4a574d59cd689147db98ef70e56f8d72b66a510a13dbec98561cef6926146ce6`.
Use the round 25 one-body optimizer with the b7 budget chosen below.
Round 28's candidate is SHA-256
`fde9d8d87c6c102dbf0a77c73242588ac70b9c3bc770b91aed0eb0f063efcdcd`; emitted circuit hashes are in the manifest.

```sh
python normalize_light.py "$CAPS/c24.npz" "$CAPS/receipt.json" c24 "$OUT/normalized"
python oriented_pages.py "$OUT/normalized/chart.npz" "$OUT/static" --J 5
# static T×Q plus a reserve of 16,000: 12,023,831.
python polish_e1.py "$OUT/normalized/chart.npz" "$OUT/polished" --arms alternating --iterations 32 --rounds 18 --stop-at-E1 .01965 --max-cost-product 12023831
python oriented_pages.py "$OUT/polished/alternating.npz" "$OUT/exact" --J 5 --emit
python freeze_e1_audit.py "$OUT/normalized/chart.npz" "$OUT/polished/alternating.npz" "$OUT/exact" manifest.json
```

[Exact lookup, word and resource receipt](exact.json) · [Frozen invariants and
circuit hashes](manifest.json) · [One-body trace](polish.json) ·
[Normalization](normalization.json) · [Prepared layout](normal-static-price.json).
