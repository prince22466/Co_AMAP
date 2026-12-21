# Joint FeMoCo window label and binary orbital branch search

This is an R27/B23/C16 b5 diagnostic on the Round 9 *adapted low-three*
archive. The original FeMoCo FCIDUMP, fixed shifts, and official
evaluation are unchanged. Only two-body word E2 is used for chemistry;
the regenerated one-body words are part of actual emitted lookup counts,
not a valid one-body submission.

## Search variables and controls

For each physical column across one 64-address window, the three low
bits have a shared integer label q in 0..7. The physical sign gauge
requires the top two bits of a b5 angle word to agree. Each row then
has exactly two valid angular words, q and q+24. Switching branches is
a signed quarter-turn (mod 2π), so it can move mass across the orbital
tree without changing the structured low planes.

A shared-label move changes two to four adjacent molecular factor
groups. The first-order molecular word gradient on the starting archive
ranks common labels. Use 24 distinct (window, column) proposals and
the same slots and initial weights in all four arms: weights only,
labels only, branches under fixed labels, and jointly updated labels
and branches. All arms use the same local grouped PSD fit. Within each
affected group the branch-enabled arms score per-row alternate branches
by their finite exact frozen-weight error change. With x=WᵀF, changing
one row feature from f to f+d changes its group's Gram by
h dᵀ + d hᵀ + β d dᵀ, where h=xᵀW[row] and β=‖W[row]‖². The finite
expression includes the residual and curvature terms; it is not an
angle derivative extrapolated over a quarter turn. Its rank-two form
agrees with explicit dense reconstruction in a synthetic check.

The branch-enabled arms test two shortlisted single flips and, when
applicable, a coordinated proposal of up to six improving flips.
Every tested branch dictionary receives its own exact group PSD fit.
Each complete window transaction must reduce E2 and stay below the
exact J7/L6 DFS limit of 1,348 forward Toffolis. This provides a matched
ablation of move types and slots, not a match in the number of per-group
linear-algebra calls. Static and adaptive slots are both selected from
the same immutable Round 9 seed, so the control is not tuned separately.
Exact score-neutral acceptance is not claimed; 1,348 is a scenario
budget using λ=52, not the normalization of these rejected words.

## Reproduce

Hydrate the unchanged FeMoCo verifier/FCIDUMP under `V` and use the
Round 9 adapted b5 low-three archive from `template/adapt_offsets.py`.
Pin the input bytes as reported in the receipt. With `P` as Submission
16 dfthcsos, `S14` the original Submission 14 archive, and `R9ADAPT`
the adapted archive:

```bash
R="$P/research"; HERE="$R/round10/labels"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$R/round9/template:$R/round8/init:$R/round8/budget:$R/round7/joint:$R/round7/architecture:$R/round6/fit:$R/round5/budget:$R/round4/budget:$R/round4/precision:$R/round3/budget:$R/round3/fit:$R:$P:$V"
python "$HERE/joint_windows.py" --test
for arm in weights labels branches joint; do
  python "$HERE/joint_windows.py" "$S14" "$R9ADAPT" "$OUT/$arm" --arm "$arm" --trials 24
done
```

## Matched move types

| Move type | Official word E2 (Ha) | Exact forward T | Peak ANGLE Q | Accepted |
|---|---:|---:|---:|---:|
| Round 9 adapted seed | 6.117421 | 1,245 | 115 | — |
| Weight-only continuation | 5.971873 | 1,245 | 115 | 24 |
| Label-only continuation | 5.986219 | 1,243 | 115 | 5 |
| Branches under fixed labels | 5.237305 | 1,245 | 115 | 24 |
| Coordinated labels and branches | 5.621097 | 1,245 | 115 | 13 |

Branch-only was best: 14.39% below the seed at identical emitted cost,
12.30% below the matched weight-only control, and 6.83% below the coordinated continuation. The joint continuation
reduced error 8.11% at the same emitted cost as its seed, and 6.10%
against labels alone for 2 more T/pass. Both
[branch-only](exact-branches.log) and [joint](exact-joint.log) lookups
passed 90,112 exact dirty-word and inverse applications. Best E2 still
misses 0.020 Ha by 262×. Label-only was slightly worse than weight-only under this budget. No official score is inferred.
Receipts: [weight only](weights-only-checkpoint.json), [label only](label-only-checkpoint.json),
[branches](branch-only-checkpoint.json), [joint](joint-checkpoint.json).

On the joint words the [relaxed union-span floor](joint-floor.json) is
2.493653 Ha versus 2.885061 Ha on the Round 9 seed. This intentionally
removes group, rank and PSD coefficient restrictions and freezes orbital
directions. Its 13.57% reduction shows the directions themselves moved
toward the target, but even this relaxed refit cannot rescue these words.
Reproduce with Round 9 `template/dictionary_floors.py`.

The analogous [branch-only relaxed floor](branch-floor.json) is 2.613444 Ha.
