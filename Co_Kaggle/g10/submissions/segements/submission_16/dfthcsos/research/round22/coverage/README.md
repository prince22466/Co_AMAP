# Distribute new orbital support rather than repairing one local pocket

This test uses the unchanged FeMoCo packed target and the prior rounds' **exact symbolic** support. For each missing ordered matrix entry, count how many of its two packed labels are missing from the pooled group rows. Squared missing-target mass splits into three disjoint classes.

| Design | Same-group support floor | Both pair labels available but no common group | Exactly one label missing | Both labels missing |
|---|---:|---:|---:|---:|
| R20 Core24 | 1.440461 Ha | 27.4% | 66.4% | 6.2% |
| R21 wide | 1.345532 Ha | 20.8% | **71.4%** | 7.8% |

For R21, **79.2%** of squared missing mass involves at least one pair label present in no group; **20.8%** is purely a grouping problem. Regrouping existing rows may recover some of the latter, but can't recover the former. Accordingly the best case with arbitrary cross-group coupling and the same exact pair-label pool is still 1.197414 Ha.

We also give a very generous hypothetical repair: touching a physical orbital index releases every missing entry that references it, with no row, rank, PSD or lookup cost. Count each entry at most once in the score for an index (e.g. duplicate physical labels in diagonal terms); summing the largest k scores can double-count *between* indices, so it is an optimistic upper bound on gains from k touched indices. Even this needs at least **19 distinct indices** to close the R21 support gap, or at least **20** on R20. The example actual greedy ten-index choice releases 0.864 Ha² in R21 and still leaves a 0.972490 Ha floor. The greedy set is illustrative, not a certificate for every choice of ten. Nor does this metric require new orbitals to have any particular individual row sparsity: a single richer row can touch many index pairs at once. The result rejects exclusively localized *support repair*, not any different dense architecture.

Next, prioritize wider reforms that add missing pair labels and then bring them into the same group with their already-represented counterparts. Use the group-aware witness separately; neither opening individual labels nor reaching a high rank implies a good fit.

Reproduce with unchanged S14 and the pinned R20 Core24 combined and R21 wide-completed archives. Put the [Round 21 symbolic support helper](../../round21/controls/decoded_support.py) on PYTHONPATH with the ordinary scoring imports:

    python -m unittest -v test_coverage_deficit
    python coverage_deficit.py S14.npz receipt.json R20-combined.npz R21-wide-completed.npz

The receipt contains input digests, missing masses and a trace of idealized repairs. This is a fixed-geometry screen, not an official score.
