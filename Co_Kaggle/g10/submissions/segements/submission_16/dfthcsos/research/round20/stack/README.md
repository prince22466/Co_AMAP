# Move the non-ANGLE cost cliff, then screen chemistry

All results are for the fixed FeMoCo molecule. The segment cap is
111,853,319.61051792 (30× vs unchanged local Submission 14). The numbers below are
either unchanged-chemistry exact ANGLE diagnostics or explicitly hypothetical
stack-cost scenarios, not accepted candidates or new verifier scores.

## A wider b7 basis can cost fewer qubits

Start from the [R18 R20/B31/C15 coefficient-only fit](../../round18/tails/README.md).
Exactly lift every rotation word from b6 to b7, preserving the angles. As a
controlled expansion, append two basis slots to each group, with zero weights
and words either zero or copied from the preceding slot. The original columns,
channel offsets, `h1_prime`, and all energy metrics stay the same. This simulates
the cost of a B33 design before learning new orbitals; the reported circuits
perform the exact XOR on every address, including the additional declared rows.

The official inner state-prep model chooses smaller QROAM blocks for B33/b7:
with 17-bit inner words, a 32-word block's workspace exceeds the 525-qubit
rotation threshold. The 16-word block fits. This is a discontinuity in a
mandatory cost, not a way to bypass chemistry or circuit checks. The fixed
state-prep/Givens T rises by 333, but the heuristic temporary qubits fall by 239.

| b7 shape | New-slot words | Inner QROAM block | Fixed T | Inner temp. Q | Exact J8 T/pass | Peak ANGLE Q | Scored Q | λ=52 cost |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 20/31/15 | None | 32 | 3,442 | 508 | 1,137 | 120 | 644 | 191.417M |
| 20/33/15 | Zero | 16 | 3,775 | 269 | 1,201 | 120 | 407 | 130.730M |
| 20/33/15 | Copy last | 16 | 3,775 | 269 | 1,191 | 120 | 407 | 130.307M |

Each case passed 81,920 dirty XOR/undo comparisons. The best padded case cuts
the scenario cost 31.9%, yet would need λeff≤44.636, below the rigorous
46.786 normalization floor. At that floor it still needs 142 fewer T/pass.
E2 stays 2.235495 Ha, far above 0.020. Do not treat this unchanged fit as an
improvement to promote. Directly lifting the
[R22/B27/C14](../../round17/aspect/README.md) control also leaves awful b7/b8
costs (189.609M/202.136M at λ=52, versus b6 102.785M), because its QROAM
block also doubles. At b8 the extra two B33 slots no longer trigger a useful
fallback to a smaller block.

## A separate narrow-stack regime makes eight-bit precision possible on paper

Scan 8≤R≤170, 6≤B≤65, 450≤R B≤1100, 290≤R C≤450, C≤B. Admit shapes
only if both fixed FeMoCo spectral relaxations allow a 20 mHa approximation:
the positive semidefinite chemist-pair tail and the joint symmetric/
antisymmetric reshuffle tail ([R4 analysis](../../round4/budget/README.md)).
Charge 1,100 or 1,300 hypothetical forward T, **twice** in the objective,
and the exact official non-ANGLE cost. Consider J5 and J8 at attainable
physical widths in the existing DFS compiler family, selecting by scored
Q; no envelope number claims a circuit attaining the stated T. Selected cards
compare resource arithmetic directly against the unchanged verifier.

| Stratum at λ=52 | b6, 1,100 / 1,300 T/pass | b7, 1,100 / 1,300 | b8, 1,100 / 1,300 |
|---|---:|---:|---:|
| Earlier neighboring aspect ratios (scan subset) | 1,188 / 641 | 381 / 0 | 0 / 0 |
| High-R narrow groups (R≥55, B≤16) | 645 / 645 | 645 / 530 | **550 / 52** |
| Wider groups (B≥33) | 4 / 0 | 0 / 0 | 0 / 0 |

R29/B18/C10 gains b7 budget by using **J5**: 1,240 T/pass at λ52, versus
the earlier J8-only maximum of 1,082. R145/B7/C2 yields b8 J5 cap **1,473
T/pass**, fixed T=3,399 and total scored Q339. But it is also pinned to the
barely sufficient rank cap of 290. For a stronger budgeted research
shape consider **R135/B7/C3**: rank cap **405**, a 10-bit address (1021 total
rows), b8/J5 cap **1,332 T/pass** at λ52, 110.704M for the hypothetical 1300
T/pass. Nineteen of the 52 b8 survivors at 1300 use a 10-bit address and 33
use 11 bits; R144/B7/C3 is maximum nominal rank 432 in the latter stratum,
but has essentially no slack at the hypothetical 1300 T/pass.

## Narrow pencil test: higher precision alone is not the answer

Use the high-headroom R145/B7/C2 shape, whose unrestricted rank-290 molecular
projection reaches 19.858 mHa. For each target spectral component pair,
either combine the four and three leading individual eigen-orbitals, or
make seven orbitals from a three-dimensional common density frame plus a
rank-one companion. Fit the channel weights by three matched PSD sweeps.
Apply the [R19 group-aware witness](../../round19/witness/README.md) before
spending time compiling these rejected tables.

| Group geometry | Continuous E2 (Ha) | Exact b8 word E2 (Ha) | PSD group-aware floor (Ha) |
|---|---:|---:|---:|
| Adjacent spectral ranks, individual bases | 6.704929 | 6.707053 | 0.564348 |
| Balanced density matching, individual bases | **6.432834** | **6.436909** | 0.598987 |
| Balanced density matching, shared polarization | 7.474428 | 7.474506 | 2.162673 |

For the best case rounding accounts for only 4.075 mHa; geometry, not word
precision, caused the multi-Hartree gap. These witnesses exclude the tested
frozen groups, not the narrow stack regime. Cost room suggests a future
compact **joint** fit with more channel capacity (such as R135/B7/C3) and
shared quantized orbital structure, not further retuning of these spectral
initializers and not an eight-bit lift on the current wide fit.

[Exact pad receipt](padded-exact.json) · [R22 control](r22-exact.json) ·
[Shape scan](rank-stack-receipt.json) · [Narrow chemistry](narrow-geometry.json) ·
[Run log](stack.log).

## Reproduce

Use the [R16 native compilation setup](../../round16/general/README.md),
the fixed S14 and original hash-checked FCIDUMP. For the scan, generate
`physical_tails.npz` using [the R4 normalized spectral-tail recipe](../../round4/budget/README.md).
Include the R4 envelope, R5 lookup frontier, R10 lookup rebase, R19
precision and witness, and R18 spectral-frame folders on `PYTHONPATH`.
`R20_FIFTEEN` is the R18 [15-sweep checkpoint](../../round18/tails/README.md);
`R22_J8` is the R17 [R22 α=.06, β=.5 completion](../../round17/aspect/README.md).
Both archive hashes and the exact slot resources appear in the receipts.

```bash
python rank_stack.py "$TAILS" rank-stack-receipt.json
python pad_stack.py "$R20_FIFTEEN" "$OUT/padding" --cases 33:7:zero 33:7:last 31:7:zero
python pad_stack.py "$R22_J8" "$OUT/r22" --cases 27:6:zero 27:7:zero 27:8:zero
python narrow_probe.py "$S14" "$R20_FIFTEEN" "$OUT/narrow"
```
