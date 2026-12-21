# Round 24: test an exact bank architecture against the 4.851791× milestone

The input was the full-verifier-passing Round 19 FeMoCo archive, unchanged
(SHA-256 `8669488ef36f7fcc330e31409faec68005f97cade11333b02ad83d8ae5274415`,
R65/B60/C28, precision 10, fixed normalization 49.40245515568828). No
chemistry fitting, rounding, official verifier changes or scoring replays.
The starting result is 1.851791×. Reaching 4.851791× requires whole-segment
cost ≤691,620,776.85. The fixed state-preparation and rotation term is
8,480 T and 631 Q before output registers. The ANGLE allowance is 6,038
T/pass at J5, or 5,206 at J11; Round 19 currently uses 22,691 T/pass at J5.

## Architecture and rejection

For each high-address bank, form the matrix M_b whose low-address row x
is the XOR delta F(x,b)⊕F(0,b). Allow a shared arbitrary low-only matrix S
and grant all high-only offsets, bank indicators, and low-feature caching
at no Toffoli cost in the screen. In this architecture, a nonlinear
payload gate selects one bank, ANDs its indicator with one arbitrary
low-only Boolean function and XORs one vector into the word bits by
linear fanout. That adds a rank-one matrix to the selected bank; it does
not act on other banks. Thus a particular S costs at least
Σ_b rank(M_b⊕S), using exact GF(2) rank. For any perfect matching of banks,

`Σ_b rank(M_b⊕S) ≥ Σ_(b,c) rank(M_b⊕M_c)`

by the triangle inequality, regardless of S. Matching pairs with three
different XOR strides supplied exact lower bounds for 198 configurations
(J=1..11, L=1..6 low-address bits, 3 cuts), replacing the matching bound
with the exact rank floor when L=1. This intentionally includes routes whose
explicit construction exceeds Q128, and does not charge for their routing.
A further relaxation chooses the best lower-bound cut independently for
each batch; the minimum over J stays 1,097.631M.

For L1 the matrix has one nonzero possible row, the slope. Any invertible
affine coordinate change simply partitions the original addresses into
pairs of some direction v and permutes those pairs. The best common S is
the most frequent slope; exact payload gate count is
`2^11 - max_s multiplicity(s)` for that direction. We counted all 4,095
nonzero v independently for each batch at J8 through J11, a stronger
relaxation than selecting one layout for the family. For J11 the result
is 1,988 nontrivial payloads per batch, or 13,916 T/pass even with free
routing (1,329.281M). The lowest floor across the screened set is
**1,097.631M** at J11/L2: **10,752** forward payload T before routing,
versus **5,206** allowed. The best priced explicit emitter within 128 Q is
J10/L3, **31,944 T/pass at peak Q125**, worse than the verified incumbent.

We also ruled out every arbitrary two- or three-bit affine cut at J8 through
J11 for this architecture, without enumerating the low subspaces. All
nonzero slopes in each measured direction v≥128 occurred exactly once.
A shift v≥128 outside the low subspace always exists, pairs the high banks
and never pairs two padded addresses here (the 120 pads lie in a single
128-address block). All 2^L slopes within each paired set of banks must
therefore be distinct, requiring pair rank at least L after centering.
For J11/L3 this lower bound alone is **5,376 T/pass**, i.e. **704.030M**
versus 691.621M. For a separate high-only XOR/AND selector generator, the
2^H bank flags are independent functions; the initial affine span has
dimension H+1 and each AND can add at most one dimension. Adding that
conditional charge also rejects all J8–11 four-bit affine cuts (J11 at
least 5,313 T/pass). These results do not reject all wider affine cuts
or circuits that do not compute independent bank flags.

This rules out the tested independent bank-local architecture on the
locked data, not all reversible circuits or all factorization geometries.
In particular, gates coherently sharing a low feature between several
unrelated high banks are not restricted by this proof. The data also
show why simple equality-based codebooks are unattractive: all 3,900
two-body input word rows are distinct; at J≥3 each live address has a
distinct signature inside each delta batch. The official best stays
**1.851791×**. No submitted circuit was replaced.

## Reproduce

Use the unchanged competition runtime, NumPy and Kickmix, with the
submission's modules available on PYTHONPATH. Set `ARCHIVE` to the exact
Round 19 source NPZ and use a scratch directory for generated files.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
python address_palette.py "$ARCHIVE" "$OUT/receipt.json" --selftest
g++ -std=c++17 -O3 -Wall -Wextra affine_slopes.cpp -o "$OUT/affine_slopes"
python affine_slopes.py "$ARCHIVE" "$OUT/affine_slopes" "$OUT/affine-slopes.json"
python test_affine_slopes.py "$OUT/affine_slopes"
```

[Cost survey and receipts](receipt.json) · [Affine census](affine-slopes.json)
· [Synthetic circuit checks](scan.log) · [Rank-control checks](test.log).
