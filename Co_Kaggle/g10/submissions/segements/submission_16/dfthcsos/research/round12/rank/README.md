# Compact fixed-geometry factor-rank frontier

On the exact Round 11 13-mode compact orbitals, vary the number (C)
of factor channels per group: 8, 12, 16, 20, and 23. This is a
coefficient-only ablation, not an attempt to prove that a new shape
cannot work. Lower-rank starts keep the leading singular directions of
each incumbent physical (W^T F), not arbitrary stored columns.
Higher-rank starts zero-pad the incumbent. Every arm runs three
identical cyclic exact groupwise PSD refits at its rank cap, without
moving any two-body orbital. One-body diagnostic words are regenerated
and returned to the original low-three-bit structure. The official E2
word evaluator cross-checks the packed matrix result, and the actual
lookup circuits are emitted for stock J7 and quotient-rebased J9.

The λ=52 scores are projections holding that normalization constant.
They are **not full verifier scores** or a claim that the actual λ of
any rejected diagnostic would be 52.

## Reproduce

Use the pinned original S14/FCIDUMP and the Round 11 13-mode winner as
`SEED`. Use the Round 11 orbital PYTHONPATH, adding
`$P/research/round10/arch` and `$P/research/round9/template`.

```bash
python "$P/research/round12/rank/fixed_geometry_rank.py" \
    "$S14" "$SEED" "$OUT/rank-receipt.json"
```

| C | Max total rank | Official word E2 (Ha) | Exact rebased J9 T/pass | λ=52 J9 proxy | J9 headroom (T/pass) |
|---:|---:|---:|---:|---:|---:|
| 8 | 216 | 3.287373271 | 1,105 | 94.197M | 450 |
| 12 | 324 | 3.286829765 | 1,105 | 99.872M | 304 |
| 16 | 432 | 3.286829631 | 1,105 | 105.317M | 166 |
| 20 | 540 | 3.286829631 | 1,105 | 111.839M | 0 |
| 23 | 621 | 3.286829631 | 1,105 | 115.781M | −83 |

C=12 recovers almost the entire C=16 matched result (E2 difference
0.000000134 Ha, or 0.000134 mHa) while freeing **138 additional
Toffolis per ANGLE pass** at assumed λ=52. Increasing C to 20 or 23
does not improve this fixed dictionary. C=8 is a useful diagnostic
but not a candidate shape: 27×8=216 is below the basic rank-290 lower
bound from the [fixed FeMoCo symmetric rank screen](../../round2/receipts/dual_rank.json).
The rank condition is necessary only; C=12 has no chemistry pass
and must not be treated as globally adequate.
[Exact matched receipt](receipt.json).

A separate matched repeat on the new finite-polished table retains
the same **1,105** rebased T/pass, and the same additional C=12
headroom. The lower-rank gain therefore also composes with the
observed finite-polish trajectory, not only its R11 initializer.
See [both finite-archive arms](finite-c12-receipt.json).

### Six-bit continuation envelope

Doubling these same five-bit angle words and leaving the sixth bit
zero preserves the decoded vectors exactly. For a C=12 resource
projection on the finite output's words, the J8 quotient compiler
emits 1,165 T/pass, peak ANGLE Q128 and a **108.986M** proxy. That is
72 T/pass below its λ=52 cap of 1,237; the J7 alternative leaves 62
T/pass but has six peak lookup qubits to spare. These are counts on
the exact embedded words, not evidence that freely training the new
bit stays inside the budget or improves chemistry. A natural next
experiment is to unlock sparse low-bit patterns against the E2 objective
while guarding the exact emitted budget.

```bash
python "$P/research/round12/rank/embedding_probe.py" "$FINITE" "$OUT/embed.json"
```
[Embedding receipt](embedding-receipt.json).
