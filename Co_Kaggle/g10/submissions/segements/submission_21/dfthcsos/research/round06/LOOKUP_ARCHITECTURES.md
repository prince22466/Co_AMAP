# Exact lookup architecture screen

The reference is the user-linked Submission 21 FeMoCo angle table, unchanged.
All tests examine the reversible XOR map on the 1,219 contractual addresses
and make no assumptions about incoming target words. The explicit checked
construction from Round 04 remains the best result: 3,556 lookup Toffolis per
pass, 13.063731919× vs Submission 14. At the same precision, shape, lambda, and
qubit score, a 15× result needs at most 2,682 per pass. Round 05's re-batching
screen retained J=5; this experiment changes the proposed logic network, not J.

## Screen results

| Architecture | One-pass lookups | Scratch conclusion |
|---|---:|---|
| Rank-sharing decision DAG, best independent choice per circuit | 4,985 optimistic ANDs | Direct materialization needs 290–331 clean scratch per circuit, vs 82 available |
| Independent-output quotient, best of 368 width-feasible cuts | 4,280 exact constructed count | 82 scratch; native low address bits 0–3 |
| Same quotient with 5/6 cut and new XOR output basis | 6,780 exact count in searched basis | 60 scratch |
| Same quotient with 6/5 cut and new XOR output basis | 4,725 exact count in searched basis | 73 scratch |
| Round 04, independently verified | 3,556 counted by scorer | ≤82 scratch |

The decision screen considers fixed global-per-circuit binary variable orders,
Shannon and positive-Davio branching, three deterministic legal extensions
for unused addresses, and eight random starts beyond the two natural orders.
Each search also tests pair swaps of the selected order. At a node,
`f = f0 XOR (x AND (f0 XOR f1))`. The output children are represented by
their GF(2) spans. The reduced list of selector differences only costs its
rank modulo the constant, because multiplication by the common address bit
`x` distributes over XOR. This makes the AND counts optimistic under width,
not measured scores. Counting all lower-layer products as retained and
streaming the root products through one scratch target plus a linear-control
wire would fit the stated scratch estimate but violate the 128-wire cap.
Recomputation would add cost. Tested optimistic counts range from 316 to 359
per circuit, worse than every corresponding Round 04 circuit before any
width penalty. No circuit is promoted or tested through the official scorer.

The split screen enumerates all axis cuts of the eleven address bits, not
just contiguous cuts. It counts only widths that fit the contract and tries
all 15 angle deltas. It uses exact Boolean Möbius transforms, a canonical
residual extension at missing rows, and rank-paired products modulo pure
low/high terms. The independently optimal cut for each circuit is still the
native 4/7 cut, and there is no gain from mixing cuts across circuits.

On that native cut, an exact finite certificate closes the output-basis-only
optimization: for each lane take the original independent interaction
matrices `M_j` (76 high coordinates by 15 low coordinates). For each nonzero
low vector `u`, form the matrix whose columns are `M_j u`. A full-column-rank
result means no nonzero output combination is killed by that `u`. All 32,767
nonzero `u` per circuit, 491,505 finite rank tests total, passed. Thus every
nonzero output direction in these selected interaction spans already has
rank 15 and costs eight paired mixed ANDs under this product-by-output
architecture. An XOR change of output basis cannot reduce its **3,080**
mixed products. Width and precompute remain separate. The 5/6 and 6/5 cuts
can reduce ranks using some XOR combinations, found by all single, pair,
and triple directions plus up to 2,000 random directions per lane. Those
measured reductions still do not compete.

This does not prove a global Toffoli lower bound, or rule out different
variable orders, quadratic sharing across output directions, redesigned
Givens encodings, different padding, or different chemistry factorizations.
No published baseline or verifier was modified. Do not copy the linked basis
or gates into a claimed original entry.

## Reproduce

Use the same pinned Submission 21 path as Round 04, the official verifier on
`PYTHONPATH`, and the sibling Round 05 `rebatch_envelope.py` on `PYTHONPATH`:

```bash
export PYTHONPATH="$PKG:$R5"
python bdd_screen.py --candidate "$S21" --tries 8
python shared_rank_probe.py --candidate "$S21"
python split_search.py --candidate "$S21"
python all_output_rank.py --candidate "$S21"
```

Receipts use deterministic seeds or exhaustive enumeration. These are logic
screening records, not official verification receipts.
