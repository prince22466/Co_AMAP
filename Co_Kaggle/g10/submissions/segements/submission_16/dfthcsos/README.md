# Submission 16 / DFTHC-SOS research

**Research draft. The 30× target is not met.** Best verified original arm: **1.851791×** vs S14, with **254,464 default shots** passed. See the [Round 19 summary](research/round19/README.md) and [full verifier receipt](research/round19/full/nineteenth-official.json).

**[Research handoff](HANDOFF.md):** best reproducible verified result, strongest rejected candidate, key experiments, and where to resume. [Round 30 records](research/round30/README.md).

Even without ANGLE work, the current full-size 8,480-T / 631-Q stack would cost **250.347M** at the [optimistic normalization floor](research/RESOURCE_FLOORS.md), 2.238× the 30× ceiling. The full-size track records verified improvements, but the 30× target needs a different stack or factorization. The separate compact chemistry diagnostic is not an official pass.

**Scope:** FeMoCo molecular chemistry only. This branch does not change the
reference Hamiltonian, the contest verifier, the other contest segments,
or the Submission 14 inputs. No Kaggle submission was made.

## Target and measurement

Submission 14 is **1×**. The unchanged official verifier, with 64 shots
per address and the published FCIDUMP hash, returned **3,355,599,588.32**
(cost; lower is better). Therefore 30× requires a cost of
**111,853,319.61 or less**. This is a segment cost ratio, not the
three-segment geometric-mean leaderboard score.

- Baseline source: main commit `ac3a176df6bc33e37370a8de729edaad6e33ae75`.
- Verifier: [contest files](../../../../competition_material/google-verifiable-quantum-circuit-compilation/dfthcsos/).
- Full baseline: [official JSON receipt](results/s14_official.json).
- Runtime: Python 3.12.16, NumPy 2.5.5, SciPy 1.17.0, Kickmix 1.0.0.
  FCIDUMP SHA-256 `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd`.

## Verified first-round experimental results

| Arm | Cost | S14 / cost | Notes |
|---|---:|---:|---|
| S14 | 3,355,599,588 | 1.000× | Full official run |
| Exact C60 gauge | 3,271,751,938 | 1.026× | Original ANGLE circuit bytes |
| Projected C30 + exact gauge | 3,127,077,732 | 1.073× | Original ANGLE circuit bytes |
| Gray-prefix QROM | 3,136,471,173 | 1.070× | Original 12-bit factorization |
| Refined Huffman 11-bit + Gray-prefix QROM | 2,949,257,164 | 1.138× | Original C60, word precision reduced |
| C30 + prefix QROM | 2,939,488,877 | 1.142× | C projection and compact lookup |
| C28 + Gray-prefix QROM | 2,898,824,748 | 1.158× | PSD refit and exact gauge |
| C28 + refined 11-bit angles + Gray-prefix QROM | 2,718,408,791 | 1.234× | Same verifier, modified angle tree |
| S14 + banked ANF QROM | 2,439,891,732 | 1.375× | Identical original angle words |
| C28 + refined 11-bit angles + banked ANF | 2,184,154,454 | 1.536× | Full combined run |
| C28 + margin refinement + gauge + output-basis banking (J4) | 2,024,628,196 | 1.657× | 61,828 Toffolis / 675 qubits |
| C28 + margin refinement + gauge + output-basis banking (J3) | 2,012,636,803 | 1.667× | Best in this historical comparison |

Every score in this table is from the unmodified official verifier with
64 shots per address, not from a word-only screen. Detailed [receipts](results/)
include error, gap, qubits, Toffolis, and the verifier's submission checksum.
The full C28/Gray build was also rerun from S14; its score agreed within
6.6×10⁻⁹ relative, with a different factor archive checksum from the exploratory run.
Generated binaries are not tracked here; the builder generates them
locally so the branch stays reviewable.

## What we learned

1. **The stock factorization cannot reach 30× by circuit recompilation.**
   At 12-bit precision, even zero ANGLE Toffolis and just one live angle
   word leave 13,757 heuristic Toffolis and at least 646 counted qubits.
   With S14's effective normalization, the resulting cost floor is
   438.14M (7.66× maximum at fixed S14 factors and words).
2. **Projecting the chemistry channels can save mandatory state-prep work.**
   Within each `rho` group, retain the native identity-offset direction
   and project the remaining channel space onto the dominant physical
   operator directions. The original decoded table of angle words is
   unchanged. An orthogonal change of basis inside the retained channels
   then minimizes the LCU one-norm without changing the reconstructed
   Hamiltonian of that candidate. This second stage certifies the
   augmented coefficient Gram before writing the new archive.
3. **Banking the lookup reduces the unavoidable reversible work.** The
   11-bit banked circuit groups address monomials, decomposes mixed
   products over GF(2), then uses reversible XOR operations and clean
   workspace. It does not depend on prior target values and does not
   modify the verifier. On original S14 angle words alone it reduced
   scored Toffolis from 93,237 to 72,565 and total qubits from 730 to 682.
4. **Pruning basis rows is not the same as projecting channels.** At
   B=59 the best tested target-aware pruning and compensation had
   57.95 mHa two-body error, exceeding the 20 mHa limit. It would have
   saved only eight heuristic Toffolis at this shape. Our C27 refit also
   missed the accuracy gate. Direct 11-bit
   rounding also failed the two-body gate (25.04 mHa).
5. **External comparison only.** The publicly collected varianceofx
   `8be771c31ca7` family (Kaggle
   [dataset](https://www.kaggle.com/datasets/manwithacat/vqcc-apache-public-circuits),
   version 309) independently passed the same verifier at **244.11M**,
   or **13.75×** relative to S14. Its molecular error and gap margins
   were extremely small. The factorization and circuits are neither
   redistributed nor presented as our work. See the [receipt](results/external_f8be_official.json).

For complete bounds and the finite shape scan, see
[Resource floors](research/RESOURCE_FLOORS.md). The group factorization
has to represent at least rank 290 in the symmetric pair space; the
reshuffled tensor gives independent symmetric and antisymmetric rank
constraints. The best existing 7-bit external geometry still has an
optimistic **113.27M** floor with free angle queries and one live word.
That does not rule out a new geometry. It rules out an oracle-only
rewrite at those dimensions and precision.

See [the exact angle loaders](research/QROM.md) and [physical output banking](research/BANKED_PHYSICAL.md) for output-basis compression,
[angle precision](research/ANGLE_PRECISION.md) for the lattice
refinement method and [public comparison provenance](research/PRIOR_WORK.md)
for the external references and contest-rule distinction.

## Reproduce the C28 / 12-bit arm

Use a fresh destination and the published FCIDUMP (the 128,128,348-byte
asset, not its Git LFS pointer). The verifier checks the reference digest.
Run from the repository root in an environment with the cited packages
and a C++20 compiler:

```sh
G10=Co_Kaggle/g10
HERE=$G10/submissions/segements/submission_16/dfthcsos
S14=$G10/submissions/segements/submission_14/dfthcsos
export PYTHONPATH="$PWD/$G10/competition_material/google-verifiable-quantum-circuit-compilation${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$HERE/build_submission.py" "$S14/submission.npz" /tmp/g10-s16-c28 \
  --receipt /tmp/g10-s16-c28.json
```

This builds the smaller molecular factorization and ANGLE family into the
new directory, then runs the full verifier on the generated files. It
does not overwrite the baseline or submit anything to Kaggle.

## Reproduce the best 11-bit arm

Keep the same environment and run:

```sh
python "$HERE/build_submission.py" "$S14/submission.npz" /tmp/g10-s16-best \
  --receipt /tmp/g10-s16-best.json --refine-angle-bits 11 \
  --refine-cycles 100 --margin-cycles 80 --compiler banked-basis \
  --batch-size 3 --low-width 6 --bank-bits 2
```

The [best verified run](results/best_official.json) used **62,480**
Toffolis, **664** score qubits, and 25 ANGLE circuits (maximum 120 qubits).
It uses slightly more Toffolis than J4 but fewer scored qubits, so the
product is lower. A separate [exact word check](results/best_exact_word_check.txt)
covered every valid and padded address with nonzero input targets in both
applications, including phase, workspace and cleanup. Its one- and two-body residuals
were **6.151** and **19.489 mHa**, below the 20 mHa limits, and its SOS
gap was **3.985410 Ha**. C++ and floating-point libraries can change
search tie breaks; the final verifier, not the numeric screen, determines
pass/fail on locally regenerated files.

An independent reassembly from Submission 14 inputs also passed the full
verifier: [reproduction receipt](results/best_reproduced_official.json).
It produced the same 62,480 Toffolis and 664 score qubits, with cost
2,012,636,815.68 (within 6.6×10⁻⁹ relative of the exploratory best).
The factorization archive checksum differs because the numerical fit
changed within floating-point tolerance.
