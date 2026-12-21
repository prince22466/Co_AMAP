# DFTHC-SOS compact-angle experiment

This round uses only independently produced FeMoCo data. A local
chemistry-verifier PASS and a logical ANGLE table check are different. The
R10/B40/C32 initializer is intentionally **not** a candidate for submission.

## Budget before fitting

For fixed shape, precision \(b\), and batch size \(J\):

```text
allowed forward ANGLE Toffoli
  = floor((111,853,319.61 / (lambda_eff * Q_total) - T_fixed) / 2)
```

\(T_{fixed}\) includes outer/inner preparation and the two-way Givens
cost. \(Q_{total}\) includes persistent words and the largest shared
temporary register. The threshold is Submission 14's verified
3,355,599,588.32 divided by 30. A negative budget is a conditional
exclusion for the given shape, precision, lambda and batch size, not
an impossibility result over other chemistry factorizations.

At \(\lambda_{eff}=47\), R10/B40/C32 with \(J=5\) has an upper ANGLE
budget of 1,155 forward Toffolis at \(b=7\). At \(b=8\), the original
scorer's state-preparation workspace choice jumps and even the
zero-ANGLE score is 128.31M. The R12/B48/C28 slice has a corresponding
940 forward allowance at \(b=7\) and 130.21M zero-ANGLE floor at \(b=8\).
These are arithmetic illustrations, not chemistry metrics.

## Isolating angle structure on an original compact initializer

R10/B40/C32 gives 476 addresses. Its 75 angular words are generated from
its own initial vectors in a weighted Huffman tree. This table is useful
to benchmark a small shape; its factorization is not fitted to the
chemistry gate. The unchanged word-level metric reports e1 = 1.8268 Ha
and e2 = 5.89388 Ha at b8, well outside 0.020 Ha. The shuffled diagnostic
changes chemistry and is never scored as a submission.

| Eight-bit table or backend | Batch | Mean output GF(2) rank | Mean marginal bit entropy | ANGLE T / forward pass | Evidence |
|---|---:|---:|---:|---:|---|
| Ordered, optimized banked | 7 | 55.36/56 | 0.99825 | 3,107 | Native 64-shot angle check |
| Same per-angle histogram, shuffled | 7 | 55.36/56 | 0.99836 | 3,107 | Native 64-shot angle check |
| Ordered, exact physical sign gauge | 7 | 49.00/56 | 0.99785 | 2,827 | Native 64-shot angle check |
| Ordered, new measured-copy | 7 | 55.36/56 | 0.99825 | 3,469 | Native 64-shot angle check |

The physical sign gauge's maximum aligned vector error is
`6.8e-16`: it preserves projectors, but converts 686 sign-bit
mismatches to exact top-bit duplication. This lowers ANGLE T by
9.01% with almost no change in marginal entropy. Reordering each
angle's values independently leaves its histogram fixed but does
not reproduce the exact duplication. The result favors column
structure, not marginal sparsity, as a useful compiler input. The
ordered ten-bit comparison was 3,851 T/forward at J5, and twelve-bit
4,675 T/forward at J4, both matched by native 64-shot angle checks.
These best-screened counts change batch size and are not a pure
fixed-batch ablation.

## New measured-clean copy, correct but not promoted

The low-address Möbius expansion writes f(h,l) = f(h,0) XOR a
sum of low monomials times high functions. GF(2) elimination
chooses a basis for all those high functions. A high-address lookup
writes f(h,0) into the target and the independent coefficients into
clean scratch. A controlled XOR implements each remaining mixed
term. HMR clears only the scratch, not the input or output. The
measurement's sign is paid exactly through the two halves of the
high address via conditional CZ, Z and global phase. The emitted
circuit works on arbitrary starting target bits.

Four unit tests passed, including arbitrary targets and measurement
phase/cleanup, zero-rank and repeated rows, exact basis reconstruction,
and native/static gate-count agreement. On this particular compact
fixture it is slower than the existing banked loader, so it remains
an experimental compiler option.

## New original reduced-R full-verifier results

These are separate from initializer fixtures and all use 250,624
default shots (64 per each of 3,916 addresses) in the unmodified verifier:

| Factorization | Score | T | Q | λ_eff | ANGLE T / forward |
|---|---:|---:|---:|---:|---:|
| R64/B60/C60/b12, banked J4 | 2,465,426,694.95 | 71,984 | 681 | 50.29317 | 29,180 |
| R64/B60/C30/b12, same ANGLE family | 2,424,492,889.12 | 67,681 | 678 | 52.83533 | 29,180 |
| R64/B60/C28/b11, restored channel gauge and exact angular sign gauge, banked J3 | 2,047,913,580.12 | 62,413 | 663 | 49.49064 | 26,850 |

C30 uses the same verified words, edges and ANGLE binary files. It wins
1.66% over C60 on this shape, but is 20.46% worse than PR #298's
2,012,636,802.54. The strongest reduced-R arm, C28/b11, verifies as
chemistry eligible but is still 1.75% worse than #298. Its ANGLE cost
is unchanged from #298 despite a 60-address reduction. The 30×
threshold remains unmet.

## Commands

With the original verification environment and previous owned angle
compiler modules on Python's import path:

```sh
python -m unittest -v test_measured_copy
python compact_fixture.py /path/to/compact_initializer/seed.npz --out /tmp/angle-fixtures --bits 8 10 12 --shuffle
python resource_screen.py /tmp/angle-fixtures/ordered-8.npz --brot 8 --lambda-eff 47 --J 2 3 4 5 6 7 8 9 --out /tmp/ordered-8.static.json
python check_plan.py /tmp/angle-fixtures/ordered-8.npz /tmp/ordered-8.static.json --out /tmp/ordered-8.angle-check.json
```

The measured-copy emitter for an already eligible chemistry archive is
`python measured_copy.py INPUT.npz OUT --brot B --batch-size J --low-width L`.
Then run `python -m dfthcsos.verify OUT` unchanged; angle-only success
does not bypass chemistry acceptance.
