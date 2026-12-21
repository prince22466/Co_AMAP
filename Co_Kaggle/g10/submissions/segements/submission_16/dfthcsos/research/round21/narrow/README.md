# Narrow b8 dense sign atlas: chemistry falsifies a cheap lookup geometry

R135/B7/C3, precisely eight-bit Givens words, fixed FeMoCo; no verifier or
segment changes. The test is distinct from R20's independent spectral pencils:
there are only 15 active shared amplitude seeds, each generating lots of
physically rich orbitals via signs. We selected seed magnitudes from absolute
eigen-orbitals of 64 leading target pair matrices by an eigenvalue-weighted
farthest-angular rule, fixed an amplitude vector to each aligned 64-address
window, then varied signs by the parity of the address and each physical
orbital's sign code. A sign on parent and child conjugates a tree rotation by
replacing θ with s(parent)s(child)θ; code checks reconstructed vectors against
the predicted physical sign action at every two-body address. The first 76
one-body words are an unchanged precision lift from the R18 15-sweep checkpoint.

The physical tree's parent→child index differs by a single bit, so the one-bit
code (orbital index mod 64) has **at most one low address control per angle**.
Controls alternate deterministic assignments: one seeded, arbitrary shared orbital-code
permutation, and one independently assigned permutation for each high window.
All arms fit with the same two cyclic PSD sweeps; exact molecular word-kernel
E2 agreed with direct packed tensor loss. The witness below is a same-geometry
PSD rejection, never the fit error.

| Low sign code | Exact word E2 (Ha) | Four-sweep witness (Ha) | Best bounded-layout J | T/pass | Scored Q | λ=52 projection |
|---|---:|---:|---:|---:|---:|---:|
| One-bit natural tree code | 11.264083 | 11.098669 | 8 | **907** | 363 | **103.705M** |
| Shared shuffled code | 11.314655 | 11.023655 | 7 | 1,597 | 355 | 126.894M |
| Per-window shuffled code | 11.270059 | 11.109452 | 5 | 2,606 | 339 | 156.748M |

The cheap arm satisfies the λ=52 projection but fails the 0.020 Ha E2 gate
by a large margin. Switching signs on rich rows without changing magnitudes
per group is not sufficient. Shuffling mostly increases cost and does not
recover material chemistry. Do not retry this class by more coefficient-only
sweeps. To reuse its cheap lookup structure, propose multiple genuinely
different magnitudes within address blocks and fit them against grouped
target error, rather than only adding new sign classes. Costs of such richer
geometries are not guaranteed. None of these arms is a full verified candidate.

The exact support recheck is based on quantized quarter-turn identities, not
floating values. For example, the one-bit orbitals have 38–70 live physical
components, while checking raw decoded nonzero values incorrectly labels
rotation cancellations as nonzero. Across groups the exact allowed union still covers all 8,561,476 ordered entries, so the support-only floor is zero. Rich support does not imply good tensor
subspace alignment. See the receipt for support floor and emitted lookup.

## Reproduce

Use the R16 native compilation setup; add the R18 spectral-frame, R19
precision and witness, and Round 21 exact-support script directories to the
Python path. Use the fixed S14 and R18 (15-sweep) diagnostic listed by hash in
the output. From this directory:

    python sign_atlas.py S14.npz R18_FIFTEEN.npz run --sweeps 2
    python exact_atlas.py S14.npz run exact

The second command recomputes exact support and emits/tests the best
one-bit lookup using the same dirty-target XOR/undo checks as R19. These
are lookup-only checks, not all official shots or a full verifier run.
