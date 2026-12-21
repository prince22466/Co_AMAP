# Can coefficient refitting rescue the 7-bit S14 projectors?

**No for these specific fixed projectors and groups.** With Submission 14's
original 65 groups of 60 atoms, nearest-rounding to seven bits on the
weighted Huffman tree gave 0.29719531 Ha two-body error. Refitting every
coefficient Gram block independently with no rank restriction lowered it
to 0.19629598 Ha. More importantly, a validated cone-dual witness gives
a **0.11025643 Ha lower bound** on the attainable error, over 5.5 times the
strict 0.020 Ha cutoff. This is not a bound for learned 7-bit projectors,
every Givens chart, a different grouping, or the whole competition.

| Seven-bit fixed chart | Rounded two-body error (Ha) | Best refit observed (Ha) | Direct dual lower bound (Ha) |
| --- | ---: | ---: | ---: |
| Original S14 tree | 0.30270532 | 0.19874644 | 0.02128462 |
| Weighted Huffman tree | 0.29719531 | 0.19629598 | 0.11025643 |

The original tree control also fails the coefficient-only relaxation. The
different conservative lower bounds are witnesses, not the respective
optimal errors; the observed errors after refitting are very close.

## What was relaxed

All inputs come from the official packaged FeMoCo FCIDUMP and fixed shift,
plus Submission 14's original U, W and tree as a baseline. No third-party
factorization or modified scorer was used. Constraints on one-body error,
SOS gap, raw LCU norm, channel count, qubit cap, and actual circuits were
omitted in this diagnostic. Thus satisfying the bound would be necessary,
not sufficient, for a submission. The relaxation allows any per-group
60×60 positive semidefinite Gram block, even with unlimited copies C.

Pack the symmetric pair axes with a factor of sqrt(2) for off-diagonal
entries; this preserves the full four-orbital Frobenius norm. Let M be the
reference pair tensor after the fixed shift, and Q_r an orthonormal basis
for the span of the rank-one projector vectors in group r. A valid refit
of these atoms would have pair Gram G = sum_r Q_r Y_r Q_r^T, Y_r PSD.

Holding the other blocks fixed, the exact minimizer is the PSD projection
of the remaining target into Q_r. Implementing cyclic block updates on
the projected residual gives a primal solution. With residual R = M−G,
construct a dual test matrix D from R by subtracting the sum of embedded
positive parts of its block projections and a tiny identity safety
shift. Then Q_r^T D Q_r is negative semidefinite for every block, so
< D, G > ≤ 0 for every feasible G. Cauchy–Schwarz gives
||M−G||_F ≥ <D,M>/||D||_F. Feasibility and the ratio were independently
recomputed in full packed molecular coordinates. The largest projected
dual eigenvalue in the recheck was −5.21e−7. This is a conservative
floating-point certificate, not a formal interval-arithmetic proof.

## Reproduce

Use the package setup and original S14 artifact from the G10 official-replay
instructions. Put the previously published angle_screen.py next to these
sources (or include its directory on PYTHONPATH). Use the same official
dfthcsos package, with the original LFS FCIDUMP bytes and Kickmix.
Commands below use one computational thread:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python fixed_atoms_fit.py "$S14/submission.npz" --bits 7 \
    --sweeps 120 --report-every 5 --save-state fixed-huff7-state.npz \
    > fixed-huff7.jsonl
python fixed_atoms_fit.py "$S14/submission.npz" --bits 7 \
    --init-state fixed-huff7-state.npz --no-stop --sweeps 150 \
    --report-every 25 > fixed-huff7-tight.jsonl
python fixed_atoms_fit.py "$S14/submission.npz" --bits 7 --tree s14 \
    --sweeps 140 --report-every 10 > fixed-s14-7.jsonl
python -m unittest -q test_fixed_atoms_fit
```

The continuation validates exact agreement of the Givens table and its
QR factors before reusing a state. Tiny numeric differences across BLAS
implementations are expected. The conclusion depends on the margins,
not on decimal-for-decimal parity.
