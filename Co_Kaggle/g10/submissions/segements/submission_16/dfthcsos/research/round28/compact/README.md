# Round 28: rebuild a compact pair chart instead of extending it

Round 27 head pin: `0f0aea07039a68d057d77a721fba441d27491ce7`.
The original official FeMoCo instance, accuracy thresholds of 0.020 Ha E1
and E2, and verifier are unchanged. This work rebuilds candidate physical
orbital dictionaries from scratch; no Round 26 or 27 angle words, fitted
coefficients, or candidate orbital rows are retained. The official
Submission 14 target input is SHA-256
`14d5cc25eb3bf82a9ccb87c811db28d127bef6d28697dd190dc1e875de3bfe69`.
The round ceiling is 691.621M; the eventual 30× ceiling is 111.853M.
These are rejected chemistry experiments, not submissions or speedup claims.

## Geometry and controls

For group orbital labels i, j, use the exact axes e_i and one normalized
pair (e_i+e_j)/√2. In packed symmetric-pair coordinates these rows make a
triangular, invertible chart for the chosen diagonals and edges. A subgroup
can share coefficients across distant orbital pairs without using a dense
individual word. Every selected pair imports its endpoint diag rows.

- **Local control:** the full symmetric square of seven selected orbitals,
  plus one common diagonal, for 29 independent packed coordinates.
- **Cross-linked:** the same 29 physical directions per group, but choose
  interacting residual pair coordinates anywhere in the molecule, not just
  within one clique. Word rows remain sparse and legal. The slower exact Ritz
  variant admits candidates by positive spectral gain instead of unsigned
  coupling strength, addressing repeated negative-residual groups.
- **Matched work/capacity:** each R×31×15 comparison uses 29 physical pair
  directions and two padded duplicate words per group, the same rank-capped
  PSD initialization and exact five block-coordinate refits. Increasing R
  adds costly slots; it is not counted as a matched-shape advantage.
- **Paired Hadamard control:** reselect the whole chart in a fresh orbital
  frame. Disjoint 2×2 Hadamard pairs are chosen by increase in target energy
  captured by diagonal pair-coordinate rows. Each 2×2 leaf is added to a
  Givens chart so the rotated axes and the two-axis normalized
  polarizations still decode exactly on the same three-bit angular lattice.
  The original target is transformed with a sparse verified orthogonal
  packed-pair representation; chemistry is checked against the real target.

The three-bit two-body codes were also promoted to eight *official* bits by
adding trailing zero bits and rebuilding the one-body words. The E2 equality
holds to displayed precision. E1 improves from 53.1944 to 2.23890 Ha in the
original frame, but does not pass, and the extra declared word bits substantially
increase preparation resources. Offset optimization was not performed; native
W=0 in this comparison. Measured normalizations are not projected toward the
resource cap.

## Results

| Whole chart | R | Exact word E2 (Ha) | Missing grouped-support floor (Ha) |
|---|---:|---:|---:|
| Seven-orbital clique | 20 | 6.134808 | 6.111856 |
| Cross-linked | 20 | 2.332728 | 2.171934 |
| Seven-orbital clique | 42 or 64 | 6.111320 | 6.078250 |
| Cross-linked | 42 or 64 | 2.332728 | 2.171934 |
| Cross-linked, paired Hadamard | 20 or 42 | 2.292055 | 2.023166 |
| Cross-linked, exact positive Ritz | 20 | 2.067629 | 1.697975 |
| Cross-linked, exact positive Ritz | 42 | **1.936147** | 1.443497 |

Missing grouped-support bounds simply omit target coordinates for which
no common group can supply both endpoints. They are necessary bounds for
that *fixed grouping only*, independent of regressions or local fit optima.
For linked R20 the less constrained joint pair-union projection floor is
1.752789 Ha; for the best Ritz R42 chart it is 0.938121 Ha.
The lack of grouped cross terms is already decisive here. Unlike naive
cross ranking, exact positive Ritz admission avoids the flat R20→R42
result, but the best resulting chemistry is still over 96× the gate.

The R20 b3 cross-linked family emitted exactly at **978 T/pass, peak Q113,
scored Q239**, with 57,344 dirty-output/padding/XOR/undo checks and parity
with the official resource API. It permits λ≤100.215 under the *hypothetical*
30× resource ceiling, but the measured no-offset λ is 1301.43. It misses
both chemistry gates and both actual-cost envelopes. The matched b3 R20
clique was counted at 947 T/pass but not emitted. R42/R64 naive linked
lookups cost 1,573/3,120 T/pass with no chemistry improvement. The R20
paired-Hadamard and exact Ritz emitters verified another 57,344 cases
each at 994 and 1,037 T/pass, respectively (both peak Q113, scored Q239).
The R42 Ritz arm costs 1,830 T/pass, scored Q282, in exact census only.
The hypothetical 30× layout permits λ≤50.3354 on R42 Ritz, versus its
measured 1412.29. The absolute resource product at that measured λ is
3.138B before the hard chemistry rejection.

## A class-level negative result

On the target's diagonal pair block H_D, suppose each channel's diagonal
support is restricted to at most m orbital labels in the original coordinate
frame. For any vector v, (vᵀy)²≤m Σ_j v_j²y_j² holds for each such channel y.
Thus the witness M=vvᵀ−m diag(v²) has nonpositive overlap with every feasible
Gram. A positive overlap with H_D divided by ||M||_F lower-bounds full E2.
The optimized m=8 witness proves **E2≥1.851244 Ha** for *every* such
eight-label diagonal-support chart, regardless of number of groups or
coefficient refits. It remains valid for arbitrary overlaps and broader
off-diagonal geometry, as long as that diagonal support restriction holds.
The same test is inconclusive at m=29. This is not a lower bound for all
b3, dense, or nonlocalized rotated charts.

## Reproduction

Use the identical Submission 14 archive, official FeMoCo data/verifier
and the existing `quantized_pursuit`, `compact_lookup_frontier`,
`compact_qrom`, `prefix_dfs`, `rebase_lookup` and `check_words`.
Use one thread per BLAS/OpenMP/Rayon worker and new output directories.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
python test_pair_chart.py
python coupled_pair_chart.py "$S14" numeric --groups 20 42 64 --bits 3 8
python pair_geometry_price.py numeric prices \
  --include clique-R20-b3 linked-R20-b3 linked-R42-b3 linked-R64-b3 linked-R42-b8 \
  --emit linked-R20-b3
python coupled_pair_chart.py "$S14" rotated --rotate --groups 20 42 --bits 3 8 --arms linked
python pair_geometry_price.py rotated rotated-prices --include linked-R20-b3 linked-R42-b3 --emit linked-R20-b3
python coupled_pair_chart.py "$S14" ritz --groups 20 42 --bits 3 --arms linked_ritz
python pair_geometry_price.py ritz ritz-prices --emit linked_ritz-R20-b3
python pair_support_certificate.py "$S14" support-witness.json
```
