# Round 12 — a cheap exact lookup with invalid chemistry

The independently and officially verified speedup remains **13.063731919×**
(cost 256,863,782.05 versus the 15× cap of 223,706,639.22). No submission
has reached the goal in this research branch.

The [structured seven-bit angle experiment](CODEBOOK.md) found a lookup
that fits the resource budget: **2,644 Toffolis per pass**, compared
with the verified candidate's 3,556 and the optimistic 2,692 cap.
All 15 generated lookup circuits pass independent arbitrary-target-word,
address, workspace and phase checks. This is an exact implementation of
the **new chemistry words**, not a claim that those words are chemically valid.
The actual grouped positive-semidefinite error is **2.024666 Ha** over
a **0.020 Ha** cutoff; the best unrestricted covariance on its fixed
orbitals would still miss at **1.250270 Ha**. No official score is claimed.

## Conclusions of the resumed swarm

- [Round 10](../round10/README.md): native seven-bit orbital pruning is
  better than fixed-word weighting but neither tested shape is feasible.
- [Round 11](../round11/README.md): native grouped straight-through and
  discrete optimization help chemistry; the nearest C44 test remains
  outside the gate and increases lookup costs. The analytical floor on
  λ_eff excludes normalization-only gains as a material solution.
- Round 12: a resource-safe parameterization changes the orbitals too
  much. Neither the tested bit-plane masks nor a short direct E2
  optimization closes the chemistry gap.

The central unresolved problem is to satisfy *both* the actual chemistry
constraints and the circuit cost envelope. None of the screened
parameterizations is near satisfying both. This is not a proof that no
valid 15× solution exists. The completed experiments do not justify
more ordinary training sweeps on these fixed starting points. Future
work needs a qualitatively different feasible encoding or factorization.

The [Round 04 reproduction and verified receipts](../round04/README.md)
remain the best deliverable. This research branch preserves source and
numeric receipts without redistributing changed or supplied binaries;
the user-linked inputs and official verifier are unchanged.

Independent follow-up: the full four-index ERI audit reproduced the
JSON exactly; all 54,855 arbitrary-word tests per circuit passed again
with seed 617. Both additional receipts are included.
