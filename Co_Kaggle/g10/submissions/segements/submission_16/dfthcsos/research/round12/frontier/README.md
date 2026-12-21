# Exact mixed-rank frontier and inactive-angle completion

Fixed FeMoCo76o113e compact R27/B23/C16, 5-bit words. No changes to
the official verifier, coefficient fits, shifts, chart, physical
orbitals, or low-three-bit structure. These are compact chemistry
rejects, not submissions or official resource scores.

## Fixed-word structural frontier

For J9/L6 with no banks the existing compiler pays 68 cache Toffolis
per circuit plus one Toffoli per two mixed rank directions per output,
rounded up. Pure-address functions do not contribute to the mixed bill.
Any invertible output-register CNOT change must contain a spanning
subset of mixed signatures. The minimum additive bill is therefore the
minimum-weight basis of the binary mixed-output span, with each
signature weighted by the ceiling of half its GF(2) matrix rank.
Enumerate its nonzero elements in Gray order and take a minimum-weight
basis by the matroid greedy algorithm. CNOT conjugation realizes this
basis while preserving exact arbitrary-incoming-word XOR.

The first eight batches have a 10-dimensional span with one rank-1
padding signature and 1,022 rank-11 signatures. The ninth batch has one
rank-10 signature and 510 rank-11 signatures. This exhausts **8,695**
mixed signatures across the best fixed geometry and proves the Round 10
quotient result of **1,105 T/pass** cannot be improved by a different
linear basis in this fixed additive compiler. The L5/L6 unbanked scan
was similarly unchanged. This is not a universal circuit lower bound.
See [basis receipt](basis-receipt.json) and [basis exact check](basis-exact.log).

## Change redundant words without changing the orbitals

The rooted Givens chart visits each child once, in topological order.
Its child is zero on entry by construction. If the parent's amplitude
is also zero, the rotation is physically inert for **every** angle.
Propagate that structural support symbolically: cosine is exactly zero
at quarter turns, sine at half turns. This avoids inferring exact
zeros from numerical tolerance. The b5 sign gauge has two legal high
branches for a fixed low-three-bit word; XOR 24 changes between them.
Only do so at an inactive rotation, preserving the original physical
vector and every low-three-bit label.

For each adjacent-angle-batch delta, enumerate high-window row subsets.
Candidate XOR relations require the resulting low-address truth vector
to be constant. An incorrect bit may be changed exactly when at least
one original endpoint is inactive. Spend those available bits to meet
the relation and accept only a lexicographic improvement in the
affected branch paired-rank bill and raw rank over the changed batch
and its endpoint neighbors. Recheck the full actual lookup after the
completion; rank at the search step is a surrogate without mixed-output
rebasing, not the accepted circuit bill.

First exact run: 23,493 of 52,275 words were inactive on entry, 1,394
changed, and the maximum reconstructed-vector difference was
2.12e-16. Official word E2 was unchanged at **3.3306740353 Ha**.
The emitted quotient circuit fell from **1,105 to 1,018 T/pass** at
unchanged peak ANGLE Q125 and scored Q378. At assumed λ=52 this changes
the scenario cost proxy from **105.317M to 101.897M** and grows the
30× scenario's forward lookup allowance from 166 to **253 T/pass** of
headroom. The chemistry gap remains, since
E2 still misses 0.020 Ha by over 166×. Both configurations passed the
exact dirty-word/zero-padding/inverse protocol: nine circuits × 4,096
inputs × two applications = **73,728** checks each.

## Reproduce

Hydrate the untouched official data as in [Round 10 rebasing](../../round10/arch/LOOKUP_REBASE.md).
Add the Round 10 arch folder and the present folder to that PYTHONPATH.
Set `A` to the [Round 11 cross-13m geometry output](../../round11/orbital/README.md);
generated binaries stay outside the repo. Use fresh scratch directories.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
F="$P/research/round12/frontier"
export PYTHONPATH="$F:$P/research/round10/arch:$PYTHONPATH"
python "$F/minimum_mixed_basis.py" "$A" "$OUT/basis" --check
python "$F/dead_branch_completion.py" "$A" "$OUT/dead3" --check
python "$F/dead_branch_completion.py" "$A" "$OUT/dead8" --sweeps 8 --checks 24 --check
```

[Three-sweep completion receipt](three-sweep-receipt.json) ·
[Exact completion check](three-sweep-exact.log).

### Longer run and direct Round 12 composition

Eight sweeps with a 24-candidate shortlist gave the original R11
archive **1,005 T/pass** at the same Q125, 3.3306740353 Ha and full
lookup semantics. This is **100 fewer Toffolis per ANGLE pass** (9.05%)
than its fixed-word lower bound; the simulated cost proxy is 101.386M
and forward budget headroom 266 T per pass. The run converged by
sweep six in this search. [Receipt](eight-sweep-receipt.json) ·
[exact check](eight-sweep-exact.log).

Run the same completed form directly on the **Round 12 finite-polish
output** from [compose](../compose/); this is not a combination of
separate best values. On this second archive, E2 remained exactly
**3.1143441454 Ha** after completion, with **1,105 → 1,007 T/pass**
at unchanged peak ANGLE Q125 and scored Q378. The full 73,728 exact
lookup applications passed. The λ=52 scenario proxy is **101.464M**
(264 additional T/pass headroom), and the unchanged chemistry misses
0.020 Ha by ~156×. Reproduce by substituting the finite-polish NPZ for
`A` in the eight-sweep command. [Composed receipt](finite-eight-receipt.json) ·
[exact check](finite-eight-exact.log).

Published receipts retain full per-batch data for the key layouts;
the scripts regenerate all checked layouts and their detailed receipts.
