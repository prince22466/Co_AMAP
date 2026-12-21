# R22 fixed-word dispatch: low-weight mixed output basis

A fixed ANGLE lookup is a vector-valued XOR function of a low and high address.
Remove pure-address terms to find each output's mixed bilinear signature.
The original quotient compiler uses the first independent existing output
signatures in register order. For the same fixed address split and words,
offer every XOR of one, two, or three members of that original basis.
Sort by the measured signature weight `ceil(binary_rank/2)` and
greedily select independent combinations. This is optimal over the
bounded pool by the linear matroid greedy algorithm, not a global optimum
over all combinations or dispatch layouts. An invertible output-register
CNOT conjugation exactly recovers the original output values, including on
dirty targets. The scoring T count includes original address cache ANDs;
does not include CNOTs, which can increase. Q stays fixed.

Unlike the earlier exhaustive R12 mixed rebase with a dimension-16 guard,
this handles mixed dimension 42 on R21 and 43 on R22 (the search adds at
most triples). Direct exact count of emitted circuits matched the static
prediction on every bank. Same word arrays, same W and same chemistry;
there is no reoptimization of angles or coefficients.

| Pinned words | E2 (Ha), unchanged | Quotient T/pass | Pair pool T/pass | Triple pool T/pass | Peak ANGLE Q | λ=52 projection (triple) |
|---|---:|---:|---:|---:|---:|---:|
| R21 completed wide | 1.617674312 | 1,174 | 1,117 | **1,111** | 128 | 106.272M |
| R22 diverse recovery | 1.588081160 | 1,239 | 1,175 | **1,160** | 128 | 108.213M |
| R22 raw coverage-price | 1.586206368 | 1,244 | 1,172 | **1,157** | 128 | 108.094M |

All three layouts passed 81,920 independent dirty XOR and undo applications,
including padding; scored Q remains 381. The second exact reduction is
79 T/pass (6.38%). At the λ=52 scenario it leaves 91 T/pass of dispatch
headroom against the 1251 cap, versus 12 previously; a small budget overrun
under stock quotient billing is not a necessary reason to reject a
candidate before this exact final check. The raw coverage-price table independently saves 87 T/pass and leaves
94 T/pass under this scenario. These are fixed-word experiment receipts;
no candidate meets the 0.020 Ha chemistry gate and no projection is a
full score.

## Exact physical gauge controls

Tested two separate physical representation freedoms on pinned R21, at the
same J8 dispatch, separately from output rebasing:

- The **internal sign** of a physical orbital amplitude can be reversed at
  the edge where it was produced and reversed again at the next rotation of
  that amplitude by adding π there. At the producing edge map θ→π−θ for
  its cosine branch or θ→−θ for its sine branch. This leaves every final
  amplitude unchanged. None of 1,144 bounded phase masks reduced the
  completed count (1,174 T/pass unchanged).
- **Global orbital sign** can toggle the top angle bit on any edge whose
  single active parent holds all the amplitude immediately before the edge.
  That sends u→−u and leaves its quadratic feature uuᵀ unchanged. The
  R21 archive allowed 3,017 active choices with all one-body words pinned.
  The locked dormant control and extended projective search both finished
  at 1,174 T/pass; neither found an improvement. This is not a bound on
  other sign searches.

All emissions in these controls independently passed the same dirty
lookup checks. The best savings here were compiler-only and required
no physical gauge adjustment.

## Reproduce

Use the unchanged verifier package and pinned FeMoCo FCIDUMP with imports
from Round 16 general, Round 13 sixbit, Round 12 frontier, Round 10 arch,
Round 9 template, Round 5 budget and their normal dependencies.
Set `R21` to the [completed wide six-bit result](../../round21/newpool/README.md),
`R22` to the diverse recovery archive (exact input hashes in receipts),
`PRICE` to the pinned raw R22 coverage-price archive (not the completed
continuation), and `S14` to the unchanged organizer-data archive.
The scripts emit binary circuits to fresh output directories but only text
receipts and code belong in the PR.

```bash
python bounded_mixed.py "$R21" "$OUT/r21-basis" --order 3 --check
python bounded_mixed.py "$R22" "$OUT/r22-basis" --order 3 --check
python bounded_mixed.py "$PRICE" "$OUT/price-basis" --order 3 --check
python gauge_dispatch.py --selftest
python gauge_dispatch.py "$R21" "$S14" "$OUT/internal" --rounds 6 --check
python projective_dispatch.py --selftest
python projective_dispatch.py "$R21" "$S14" "$OUT/projective" --rounds 6 --check
```
