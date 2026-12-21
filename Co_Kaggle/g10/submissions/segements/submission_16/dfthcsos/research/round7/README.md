# Round 7: fit FeMoCo for accuracy and cheaper lookup together

The fixed FeMoCo76o113e molecule, reference shifts, and official
verifier are unchanged. Submission 14 cost **3,355,599,588.32**.
The 30× threshold is **111,853,319.61** and the two-body chemistry
tolerance is **0.020 Ha**. A word-only error or exact resource count
on a compact diagnostic is not a full acceptance.

Prior round measured full mixed rank in the cheapest tested compact
lookup. This round distinguishes three possible levers: shaping the
molecular words while fitting, making the words sparser with structured
orbital constraints, and changing the exact circuit architecture.

## Exact commutation-only control

Reordering Givens on disjoint physical orbital pairs preserves all vectors.
The control retains the order of every overlapping pair for every trial,
then checks exact equality of every decoded vector, including diagnostic
one-body rows. It compares the canonical order with legal randomized
and word-similarity-biased orders. All exact forward counts use the same
DFS mixed-rank estimator for each J, so the control is a test of the
orbital schedule alone. It does not adjust coefficients, rotations,
precision or the scoring rule.

The script imports the static estimator and helpers from
[Round 5](../round5/budget/README.md). Point it to the matched
Round 6 compact diagnostic quantized b5 and b6 archives. It does
not create or score a submission.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# P = this submission directory; V = official verifier package parent
R5="$P/research/round5"
R4="$P/research/round4"
export PYTHONPATH="$R5/budget:$R4/budget:$R4/precision:$P/research/round3/budget:$P/research/round3/fit:$P/research:$P:$V"
python "$P/research/round7/order/commuting_order.py" --out "$OUT" "$B5" "$B6"
```

All 80 sampled noncanonical orders exactly preserved the decoded vectors
and saved **zero** forward Toffolis. For b5 the J5/J7 counts stayed
2,820/2,596; for b6 they stayed 3,270/3,058. A small or frequently matching
word delta is not enough on these tables: it must actually lower the
mixed-rank cost. The result is a finite test on two fixed molecular word
tables, not a lower bound for all Givens orderings.
[Exact count receipt](order/commuting-order.json).

## Compact native support control

Starting from the same R24/B25/C18 b6 checkpoint, impose ancestor-closed
orbital masks in the stock Givens chart and run the same two bounded native
refinement sweeps. The exact zero-edge construction is fixture-tested.
A row-specific energy-guided support of 64 orbitals increased zero angle
words from 7.73% to 21.87% but did **not** change the exact J7 forward
Toffoli count. A shared mask gave a small lookup gain, but omitted
molecular directions needed by the fit.

| Arm | Exact two-body error (Ha) | Exact forward T |
|---|---:|---:|
| Unpruned control | 0.798982 | 3,058 |
| Energy-guided support per row | 2.036555 | 3,058 |
| Matched-size random support | 3.624394 | 3,058 |
| Shared support | 4.699369 | 2,958 |

All chemistry results fail the 0.020 Ha cap. These are counts for the
diagnostic words under the same fixed J7 layout, not circuit submissions.
This distinguishes a word becoming zero somewhere from a structured
pattern that lowers lookup cost across many addresses.

For the tested shared 64-orbital mask, the entries forced to zero alone
give an **E2 floor of 4.1653 Ha**, so coefficient or orbital refitting
inside that same mask cannot rescue chemistry. The local energy-specific
masks do not share that hard obstruction (omitted-entry floor only
0.00161 Ha), but they showed no lookup reduction. See the [coverage
receipt](geometry/coverage.json) for the other tested support sizes.

For this fixed molecule and mandatory shifted target, deleting **any
single physical orbital globally** forces E2 at least **0.980230 Ha**:
this is the smallest forced-zero residual across all 76 choices, not
a bound on group-local sparsity. [All 76 witnesses](geometry/single-drop.json).

## Lookup-aware native co-fit

On matched R24/B25/C18 b6, impose 24 high-address-only low-bit
constraints on adjacent J7 batches and preserve them through every accepted
native orbital and PSD weight update. The original exact word evaluator and
emitted lookup circuits show a real but unfavorable tradeoff:

| Arm | Exact E2 (Ha) | Exact ANGLE T/pass | Peak ANGLE Q |
|---|---:|---:|---:|
| Unconstrained control, two sweeps | 0.798416 | 3,058 | 122 |
| 24 locked word-bit planes, two sweeps | 1.362879 | 2,914 | 122 |
| 8 locked word-bit planes, two sweeps | 1.084486 | 3,010 | 122 |

The refit repaired part of the damage from imposing locks (1.830795 →
1.362879 Ha) but still increased E2 **70.7%** against control for only
**4.71%** fewer lookup gates. This rules out this particular lock schedule,
not other ways to learn compressible words from the beginning. An eight-plane
sensitivity run saved only 48 T while still worsening E2 by 35.8%.
[Method and replay](joint/COFIT.md) · [Paired receipt](joint/paired-receipt.json).

## Truth-window lookup architecture

Replace the high-address ANF-prefix cache with disjoint truth-prefix
windows. Each window emits its own low/high mixed products; windows
containing only padding emit no data. This is a different exact
decomposition of the same words, not discarded addresses.

| R27 diagnostic | New forward T | Previous DFS T | New cost proxy at λ=52 | Previous DFS proxy |
|---|---:|---:|---:|---:|
| b5 | 2,331 | 2,596 | 157.575M | 159.594M |
| b6 | 3,069 | 3,058 | 186.927M | 186.498M |

The b5 circuit uses J11 and **128** ANGLE qubits. Extra score qubits
reduce the net proxy gain to **1.27%**. The unchanged molecular table
still fails chemistry and would need λ_eff ≤36.912 for a 30× resource
result, below the physical floor. b6 got slightly more expensive.
Seven emitted b5 circuits passed 4,096 inputs in both directions
each (57,344 total applications), including dirty inputs and padded addresses.
[Exact circuits and measurements](architecture/shannon.json).

## Handoff

The local verified best stays **1.832288× S14**; none of these compact
experiments passes chemistry. For the next joint run, use address-window
structure *at initialization* and allocate constraints by low chemistry
sensitivity **and actual gate savings**, rather than imposing a fixed
number of locked planes late in training. Hold shape and training budget
constant, compare an unconstrained control, and take exact same-table
resource checkpoints before spending time on longer chemistry sweeps.
Do not globally delete orbitals or assume elementwise zeros reduce mixed rank.

Fixed J7 testing on the **literal** 24-plane co-fit table, without applying
another sign gauge, found 2,914 T/pass for ANF DFS and 2,925 for Shannon
windows. Both use 375 score qubits. The b5 architecture gain did not
stack with the b6 co-fit at this geometry.
[Literal same-table test](architecture/locked-lookup.json).

To rebuild the actual b5 architecture (from the R27/b5 Round 6 diagnostic),
use the same imports as above plus the Round 7 architecture directory:

```bash
export PYTHONPATH="$P/research/round7/architecture:$PYTHONPATH"
python "$P/research/round7/architecture/shannon_lookup.py" --out "$OUT" "$R27_B5" "$R27_B6"
python "$P/research/round7/architecture/check_shannon.py" \
    --case "$R27_B5" --batch 11 --prefix 2 --lo 6
```
