# Round 18: add controlled physical tails to a compact FeMoCo fit

The starting point is the [R17 assembled-rank-300 R20/B31/C15 J8 completion](../../round17/aspect/README.md), archive SHA-256 `db384829feccf2aacdbc48e7ea6577aded322ccf8340fcd1d73106c6378feb17`. All 620 initial physical rows have one or two effectively nonzero components (`abs(u)>1e-10`). The 76 one-body angle rows and all molecular data are fixed. Every arm makes the same two PSD sweeps (first forward, second reverse), with one geometry transaction at most per group visit. This is a fixed-FeMoCo diagnostic rather than an official score.

After the ordinary optimal local PSD refit, project the current two-body residual back onto each orbital row through its fitted channel coefficients. For (F_i=\operatorname{pack}(u_i u_i^\top)) and (Z=W^\top F), the ascent direction is proportional to (\operatorname{unpack}((WZ R)_i)u_i), where (R) is the post-refit residual. Keep the highest-magnitude inactive orbital components only: one or two in the sparse-tail arm, four or seven in the dense-tail arms. Move by three angular displacements along the normalized tail, encode and reconstruct native six-bit words, and preserve incumbent words on provably inactive branches. Dense proposals must decode to **at least five** physical components, rather than merely setting unused angle words.

Rank candidates by exact fixed-weight residual improvement of a single chart row. Refit the top six proposals per group against the same whole residual; accept only when the exact PSD improvement is positive and the true compiler lookup bill fits a J7/J8 scenario limit (1,297/1,251 T/pass, respectively). Dense price divides the refitted improvement by (1+\max(0,\Delta T_{J8})); dense gain and sparse gain just maximize the chemistry improvement. The fixed-weight merit includes the second-order Gram update. A small dense-matrix oracle passes.

| Arm | Exact E2 (Ha) | Geometry acceptances | Final rows with ≥5 physical components | Numerical packed Gram rank | Exact J8 T/pass before dormant completion |
|---|---:|---:|---:|---:|---:|
| Frozen words, two alternating PSD sweeps | 2.503107157 | 0 | 0 | 300 | 1061 |
| Sparse tail, gain | **2.408107945** | 40 | 4 | 300 | 1249 |
| Dense tail, gain | 2.434807734 | 13 | 13 | 300 | 1251 |
| Dense tail, price | 2.431097906 | 16 | 16 | 300 | 1249 |

Relative to the matched alternating-sweep control, dense gain lowers E2 by 2.73%, dense price by 2.88%, and sparse gain by 3.80%. Dense price accepts three more rows but does not outperform sparse gain at this budget. The dense arms spend the compiler budget in their first sweep, including 120 additional positive-chemistry exact offers rejected in each second sweep. The smaller-action arm improves throughout its second sweep. None of the arms is competitive with the independent [longer unchanged-word forward refit](../tails/README.md) in this round; do not infer densification would be preferable to another pure coefficient sweep from this test. None comes close to the 0.020 Ha E2 gate.

All original emitted J8 candidates passed 81,920 dirty XOR/undo applications each. See JSON receipts for decoded support histograms, actual circuit metrics and resource scenarios. The rank shown is stable at relative cutoffs 1e-6 to 1e-12.

## Reproduce

Use the [R13 fixed FeMoCo dependencies](../../round13/sixbit/SIXTH_BIT_UNLOCK.md), unchanged prior FCIDUMP, and the `round12/frontier` Python imports from [R16 native completion](../../round16/general/README.md). Recover the starting `R20_J8` archive from [R17](../../round17/aspect/README.md).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
python dense_tail.py --test
for arm in weights sparse dense; do
  python dense_tail.py --source "$S14" --archive "$R20_J8" --out "$OUT/$arm" --arm "$arm" --check
done
python dense_tail.py --source "$S14" --archive "$R20_J8" --out "$OUT/dense-price" --arm dense --policy price --check
for arm in sparse dense dense-price; do
  python "$R/round16/general/native_completion.py" "$OUT/$arm/diagnostic.npz" "$OUT/$arm/completion" --check
done
```

## Native completion after optimizer moves

The exact inactive-word compiler restored resource margin in each geometry arm, preserving all live physical rows, all one-body words and E2. Each emitted J7/J8 layout passed all 90,112/81,920 dirty and padding cases, respectively.

| Arm | J7 T/pass | J8 T/pass | Projected J8 cost at hypothetical λeff=52 |
|---|---:|---:|---:|
| [Sparse gain](sparse-completion.json) | 1465→1245 | 1249→1194 | 109.560M |
| [Dense gain](dense-completion.json) | 1482→1267 | 1251→1190 | 109.402M |
| [Dense price](dense-price-completion.json) | 1480→1270 | 1249→1194 | 109.560M |

The projected cost is not an official score. A selective packing iteration would need to make the large-tail moves cheaper or more useful, rather than simply continuing the same greedy method. The tested search altered only a small portion of the rows, so this is not a bound on richer densely initialized model families.
