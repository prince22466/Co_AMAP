# Submission 21: exact ANGLE lookup research

**Goal: ≥15× over Submission 14. Not reached in this round.** The reproduced Submission 14 cost is 3,355,599,588.32; the 15× cap is 223,706,639.22. Costs and ratios here are for the FeMoCo DFTHC-SOS segment, not Kaggle leaderboard scores.

| Artifact / experiment | Cost | Speedup vs S14 | Evidence |
| --- | ---: | ---: | --- |
| Submission 14 reference | 3,355,599,588.32 | 1.000× | [Official](receipts/s14-official.json) |
| Submission 21 as provided | 244,109,794.94 | 13.746× | [Official passes](receipts/s21-official.json); [arbitrary-word check fails](receipts/s21-arbitrary-word.json) |
| Official QROM generator, same S21 words (J=15) | 413,848,511.75 | 8.108× | [Official](receipts/reference-xor-official.json) · [arbitrary-word](receipts/reference-xor-arbitrary-word.json) |
| Fresh separable XOR lookup (J=5) | 292,316,829.55 | 11.479× | [Official](receipts/separable-xor-official.json) |
| **Fresh quotient XOR lookup (J=5)** | **284,345,587.61** | **11.801×** | [Official](receipts/quotient-xor-official.json) · [arbitrary-word](receipts/quotient-xor-arbitrary-word.json) |
| Quotient XOR + chemistry margin refit | 284,411,770.45 | 11.798× | [Official](receipts/robust-chemistry-plus-quotient-official.json); identical lookup gates |

This PR does not change the supplied S21 circuits or factorization, change the verifier, or make a Kaggle submission. New compilers are local research and reuse the supplied chemistry as benchmark input, not as a claim of authorship or competition eligibility. No upstream or derived binary artifacts are redistributed. Source inputs were pinned to [6e25536](https://github.com/prince22466/Co_AMAP/tree/6e25536f40b1b465d5d8ed4f63f7a176e15d4df4/Co_Kaggle/g10/submissions/segements/submission_21/dfthcsos).

## Why the two checks differ

The [written contract](../../../../../../competition_material/google-verifiable-quantum-circuit-compilation/dfthcsos/SCORING_README.md#what-a-submission-must-do) specifies an XOR delta into an arbitrary incoming word register. At default settings, the unchanged official run on the supplied S21 passes 78,016 shots. The separate contract regression tests each circuit in isolation using zero, all ones, all 35 one-hot incoming bits, and eight random incoming words per address, for 54,855 shots per circuit. At least one tested incoming word gives a wrong XOR result for every one of the 1,219 addresses in ANGLE_1 through ANGLE_14; ANGLE_0 passes. No phase, scratch, or address mismatch was observed in that test. Treat 13.746× as an official-score reference, not an exact XOR result. The fresh quotient candidate passes the same independent regression.

## What changed in the candidate

`compile_xor.py` leaves the NPZ and all angle words byte-for-byte unchanged. It splits the address into low and high bits and expands each batch's word delta as Boolean polynomials. First it removes dependencies among the low/high *interaction* terms using reversible CNOT changes of output coordinates; it still emits the full low-only and high-only residuals. Then it factors each remaining coefficient matrix over GF(2). Two products of a low and high factor are grouped into one product with low-only/high-only corrections. Every nonlinear control is computed from address bits and clean scratch, never from an unknown incoming word. Scratch is uncomputed with phase correction. The net outer CNOT conjugations give XOR by the requested delta, not a transformation that depends on the incoming word. Input rows outside the FeMoCo address domain only pad the final stripe and are not used in the chemistry or claimed as published angles.

Official resources: 14,982 total Toffolis across the full scored operation (8,560 lookup, 6,422 preparation/rotations), 405 scored qubits, 128 maximum per ANGLE circuit, λeff 46.86209. The next fixed-chemistry target at J=5 is ≤2,682 lookup Toffolis per pass, down from 4,280 (37.3%). That gap is why 11.801× is not a near pass for 15×.

## Negative results and the next decision

- **Fewer channels alone.** At the inherited 3,220 lookup Toffolis/pass and unchanged shape/normalization otherwise, C≤31 is needed. R×C then gives rank ≤279, whose unrestricted two-body residual floor is 23.714 mHa against the 20 mHa limit. A C=44 fixed-group fit also missed (20.556 mHa in the recorded sweep); this particular failed fit is not a proof C=44 is impossible. The C=45 2% blend improves both chemistry margins, with a small cost increase and no new circuit claim.
- **Fewer bits alone.** Tested six-bit re-encodings have two-body error floors of 0.277–0.302 Ha (a fourth, direct alternative rounding has 0.331 Ha), even allowing cross-group unrestricted coefficient matrices over those orbitals. This rules out weight refits on those rounded tables, not all six-bit-trained orbitals. See [rounding measurements](receipts/precision-rounding.json) and [span bounds](receipts/precision-span.json).
- **Equivalent orbitals, different words.** Five sign gauges reproduced the vectors up to row sign within 8e-16; four zero-amplitude branch fillings preserved them to within 4e-16. None reduced the original separable compiler's lookup gate count in the tested J=5 and J=8 settings below the best unmodified J=5 count. [Sign sweep](receipts/sign-gauge-sweep.txt) · [Zero-branch sweep](receipts/zero-branch-sweep.txt).
- **Next gate:** test a distinct exact lookup parameterization that reuses common products across all outputs, or a jointly optimized feasible chemical dictionary and exact compiler. Before an expensive run, reject any shape whose optimistic score already exceeds the 15× cap. Require both the full official verifier and the independent nonzero-target regression.

## Reproduce from the repository root

Python 3.12; run receipts used NumPy 2.5.5, SciPy 1.18.1, and Kickmix 1.0.0. Supply the official FCIDUMP via Git LFS for its path below; `verify.py` requires its unchanged SHA-256. The compiler/test need only the ordinary NPZ, circuits, and Python APIs; the official score needs the FCIDUMP.

```bash
G=Co_Kaggle/g10
PKG="$G/competition_material/google-verifiable-quantum-circuit-compilation"
S21="$G/submissions/segements/submission_21/dfthcsos"
S14="$G/submissions/segements/submission_14/dfthcsos"
R="$S21/research/round01"
OUT=$(mktemp -d)
export PYTHONPATH="$PKG${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python "$PKG/dfthcsos/verify.py" "$S14"
python "$PKG/dfthcsos/verify.py" "$S21"
python "$R/check_angle_xor.py" "$S21" --basis  # JSON pass=false is expected
python "$R/compile_xor.py" "$S21" "$OUT"
python "$R/check_angle_xor.py" "$OUT" --basis
python "$PKG/dfthcsos/verify.py" "$OUT"

# Optional geometry and coefficient diagnostics:
python "$R/precision.py" --candidate "$S21" --out "$OUT/precision.json"
python "$R/precision_span.py" --candidate "$S21" --out "$OUT/precision_span.json"
python "$R/chemistry_study.py" --verifier "$PKG/dfthcsos" \
  --input "$S21/submission.npz" --output "$OUT/chemistry" \
  --write-robust --exact-circuits "$OUT"
```
