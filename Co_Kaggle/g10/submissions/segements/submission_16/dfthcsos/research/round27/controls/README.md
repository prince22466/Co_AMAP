# Round 27: independent physical-span and transfer controls

The only molecular data are the fixed official FeMoCo Hamiltonian and
R26/R27 team-generated charts. The first rung remains 4.851791× or
691.621M, distinct from the still-verified R19 1.851791× result. All
results below are diagnostic word tests or separately identified exact
lookup tests. None of these candidates passes the E2 chemistry gate.

## Optimize appended physical rays, not only ideal directions

The [extension quota](../quota/README.md) rules out one 59-row append-only
group on the R26 champion even with unrestricted coefficients. Two
groups of idealized directions are not ruled out, but two tested greedy
physical groups leave an optimistic span error of **0.049902 Ha**.
Optimize these 118 rank-one physical projectors directly, using
Grassmann derivatives of the complement-space projector and the joint
cross/outside residual. A continuous relaxation and a trace proxy both
converge around **0.04336 Ha**. The best actual quantized 7-bit chart
improves the unrestricted span floor to **0.044661 Ha**, still too high
for any coefficient-only fit. This is a result for the resulting fixed
chart, not a lower bound over other physical charts.

Grouping the new rays with equal block sizes and running identical
three PSD coefficient refits gives **0.174898 Ha** best, vs
**0.175262 Ha** best initial physical pool arm at the same size, and
**0.177666 Ha** previous seed. Optimizing the span by roughly 10% did
not make its new directions nearly as useful as changing retained
geometry in the winning profile route. Finite-difference gradient
and Frobenius identity controls passed.

## Regrouping for b8 precision is not automatically cheaper chemistry

Split each of 33 broad groups into four narrow groups of 14 rays and
four channels. The b8 preparation footprint lands at total scored
Q352–360 in tested static layouts instead of the usual wide b8 jump.
Keeping the top 16 channels from each original group already increases
E2 to 0.216324 Ha, and preserving only narrow physical ray blocks is
much worse. Plain 3.493585 Ha, localized 3.421894 Ha, and localized with
added physical eigen-ray candidates 3.392608 Ha, after equal refits.
The stock price cards only screen these rejected layouts; no exact
circuit replay is claimed. This distinguishes a resource cliff from
the molecular geometry cost of narrow groups.

## Less direct transport is better for E1

The solver can use already calibrated one-body words and fit native
offsets from an earlier E1-pass chart. On the R27 0.160851 Ha E2
legacy profile, keeping old words alone starts at E1 0.175345 Ha.
The selected transported-subspace start improves that to 0.147698 Ha,
but the default fresh physical basis starts at 0.102647 Ha. After 12
identical lattice/offset iterations the transported control still has
**E1 0.023655 Ha** (fail), while the fresh basis has
**0.016249 Ha** (pass). Both use the same normalized two-body chart
and exact E2 0.160851 Ha. Recompute the physical one-body initialization
after changing E2 geometry rather than assuming old exact words carry
over. The fresh basis was independently emitted and audited.

```sh
python test_span.py
python physical_span.py "$S14" "$R26" "$POOL_FULL" "$OUT/span" --steps 72
python narrow_higher_precision.py "$S14" "$R26" "$OUT/narrow"
python cohort_span.py "$S14" "$R26" "$OUT/cohort"
python transport_e1.py "$R26" "$LEGACY_NORMALIZED" "$OUT/e1-warm" --rounds 12 --TQ 10100000
```

[Physical span](physical-span-receipt.json) · [Narrow precision](narrow-receipt.json)
· [E1 transport](transport-e1-receipt.json) · [Cold exact result](baseline-joint-exact.json).

## Put one learned row in every existing b7 group

As a capacity probe rather than an append-only gate attempt, expand all
33 retained groups from B59 to B60. Project the molecular residual out
of each local span, take its strongest cross-block singular directions,
and quantize rank-one eigenvector rays of the associated symmetric
matrices. Choose each new word by an exact rank-28 local PSD comparison,
then perform three equal global block-refit sweeps. This retains all
original physical rays. Compared with equal capacity filled with
duplicate rows, the fitted E2 is **0.157243 vs 0.160453 Ha** in the exact
word kernel, on the same legacy R27 base. This does not beat the
strongest jointly mutable shape and does not approach 0.020 Ha.

The resulting 2,056-address table crosses the old whole-table boundary.
An isolated exact test with the new paired-sheet compiler gives
**9,571 T/pass**, scored **Q391**, peak **Q122**, λ cap **67.7072** for
the first rung, with all **491,520** real dirty/padding/XOR/undo checks.
This λ cap is not a measured physical normalization on the candidate;
E1 was not accepted or scored for this optional arm. Use it as a
bootstrap for jointly adapting old and new geometry, not an
append-only solution.

```sh
python distributed_append.py "$S14" "$LEGACY_RAW" "$OUT/distributed" --seed-sha "$LEGACY_SHA"
python paired_pages.py "$OUT/distributed/trained.npz" "$OUT/distributed-exact"
```

[Append control](distributed-receipt.json) · [Exact isolated lookup](distributed-lookup.json).
