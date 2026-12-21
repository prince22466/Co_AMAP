# Global span pricing on a fresh six-bit FeMoCo atlas

This experiment rebuilds all 27 two-body groups with the same original FeMoCo target, 23 orbital rows per group, at most 12 channels, exact six-bit canonical polarizations, and the same fixed one-body words. The packed-coordinate dictionaries and exact local PSD update are those of [Round 15](../../round15/init/README.md). A count tracks which directions are already covered outside the current group. Give each newly covered direction a reward α in squared Hartree, both in the greedy package proposal and in exact group choice. Removing and replacing a group evaluates the exact change in

    squared packed residual − α × number of independent packed directions.

There are six proposals per group, one construction pass, and two replacement sweeps in each arm. At zero coverage price the synthetic oracle and actual molecular trace reproduce Round 15's unpenalized forest. Reported E2 is decoded by the official word kernel and agrees with the packed residual. This is not a full official score.

| α (Ha²) | Distinct independent directions | Stored block channels (sum) | Exact word E2 (Ha) | Ideal group-support floor (Ha) | Exact J8/Q128 T/pass |
|--:|--:|--:|--:|--:|--:|
| 0, matched control | 226 | 247 | 3.561329178 | 2.455910492 | 1179 |
| .01 | 256 | 274 | 3.529170130 | 2.494586809 | 1209 |
| **.04** | **295** | **297** | **3.498584837** | **2.343973451** | **1206** |
| .09 | **382** | 322 | 3.607362701 | 2.740249603 | 1196 |
| .17 | **427** | 324 | 4.030580368 | 3.318230021 | 1208 |

All five exact emitted lookups pass 81,920 dirty XOR/padding/undo applications each. All fit the λ=52 scenario angle budget (1,237 T/pass at this layout), not the actual chemistry gate. α=.04 has 31 T/pass scenario headroom, a 1.76% original fit improvement and 69 more independent directions than matched control. Five additional zero-start equal-budget coefficient sweeps on frozen words give E2 **3.112967124 Ha** versus **3.128726705 Ha** for the unpenalized control, with lookup cost unchanged. For the first time in this fresh graph line, verified resource-compatible dictionaries clear the necessary 290 independent directions rather than being ruled out solely by their dictionary rank. Clearing this condition does **not** make a passing chemistry fit possible on these fixed words: their between-group support is far too sparse even with arbitrary signed coefficients.

For the support diagnostic, each exact canonical polarization may use only known physical coordinates in the packed chart. The idealized support floor is the norm of fixed target entries absent from every group block (including cross terms), ignoring rank and positivity. The companion numerical column count treats even Givens floating-point chatter as support, making the corresponding bound looser. Those looser bounds for α in table order are 1.9873, 1.9000, 1.8164, 2.0078, and 2.4826 Ha, all well above 0.020 Ha. Hence the conclusion does not depend on pruning numerical chatter. Adding individual directions and adding chemically useful *within-group cross terms* are distinct: .17 wins global union, but its local group-support gap is worse than .04. Prefer a cross-term-aware initializer over stronger unweighted diversity alone.

## Reproduce

Use the first-party FeMoCo inputs and runtime from R15 (S14 baseline and B6 R13 completion-first winner). Add this directory, the R15 init directory, and the R16 shape diagnostic to that setup's Python path. Pin single-thread math as in R15.

```sh
python test_coverage_atlas.py
for price in 0 0.01 0.04 0.09 0.17; do
  python coverage_atlas.py --source "$S14" --incumbent "$B6" --out "$OUT" --price "$price"
done
for label in 0p0 0p01 0p04 0p09 0p17; do
  python "$R/round15/init/check_atlas.py" "$OUT/coverage-$label.npz" "$OUT/coverage-$label.json" "$OUT/exact-$label"
done
python "$R/round15/init/matched_refit.py" "$S14" "$OUT/matched-refit.json" "$OUT/coverage-0p0.npz" "$OUT/coverage-0p04.npz"
python coverage_support.py "$S14" "$OUT/coverage-support.json" "$OUT"/coverage-*.npz
```

[Group support receipts](coverage-support.json) · [Matched refits](matched-refit.json).
