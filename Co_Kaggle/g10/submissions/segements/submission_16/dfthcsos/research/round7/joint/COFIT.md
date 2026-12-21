# Round 7 compact FeMoCo lookup-aware native polish

The pinned input is the Round 6 moderate-weight R24/B25/C18 native
six-bit diagnostic. The matched control and co-fit arm both use the same
compact group coefficient/angle sweeps, lossless top-bit sign gauge,
same quantization tree and six-bit word domain. The true two-body
Hamiltonian target and fixed shifts are unchanged.

For consecutive J=7 ANGLE batches, a low bit in column j maps the XOR
of the native low bits in j and i=j-7. Select independent column pairs,
and impose a high-address-only (address>>6) truth table on each delta.
Set the final, partially covered high bin to zero so padded rows stay
zero. Choose labels and legal ±1 ticks by a cheap gradient/curvature
ranking; do not score on this approximation. During native polishing,
reject a tentative pair update on each row if it would break the
installed equality. Other directions and all group coefficients are free.
Rank-cap PSD refits and true residuals choose all steps. Verify actual word
parity and read the original official full FeMoCo word metrics before
exposing emitted circuit statistics.

Input shape and chemistry are diagnostic. Native isotropic offsets are
set to zero in the controls, and the leading one-body spectral vectors
are regenerated for each two-body fit. In the compact co-fit arm, project
the leading low bits onto the same lookup constraints so circuit counts
are correctly measured on the entire table. Its one-body error is not
eligible evidence for a new submission. Neither arm bypasses a gate or
claims an official circuit score.

## Reproduction

Set P to the submission's DFTHC source directory, V to the pinned official
verifier parent (hydrated FCIDUMP), R3 to Round 3, R4 to Round 4, and R7
to this directory. INPUT is the moderate weighted-pairs endpoint of
the Round 6 experiment and S14 is the pinned Submission 14 archive.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$R3/fit:$R4/precision:$P:$P/research:$V"
python "$R7/compact_cofit.py" "$INPUT" "$S14" "$OUT" --planes 24 --sweeps 2
# Repeat with --planes 8 and a fresh output directory for the sensitivity arm.
```

## Result

| Arm | Locked delta planes | Exact official E2 (Ha), after 2 sweeps | Forward T (exact emitted) | Peak ANGLE Q |
|---|---:|---:|---:|---:|
| Unconstrained control | 0 | 0.798415819 | 3,058 | 122 |
| Lookup co-fit | 8 | 1.084486138 | 3,010 | 122 |
| Lookup co-fit | 24 | 1.362878508 | 2,914 | 122 |

The same control reproduced bit-for-bit during the 8-lane run.
The eight-lane arm incurred 35.83% more E2 for 1.57% fewer Toffolis.
With 24 lanes the installed constraints raised starting E2 to 1.830794930 Ha.
Constraint-preserving native moves then recovered 25.56% of that error
to 1.362878508 Ha, but the result still had **70.70% higher E2** than the
matched control. Actual savings were 144 forward Toffolis (4.71%, exactly
six per constrained lane); this remains well above the same J7 geometry's
1,140 allowance at λ=52. Both rows miss 0.020 Ha; no full score.

For scale, restricting the experiment to disjoint pairs j=i+7 places
75 columns on seven independent paths of length 10 or 11, so at most
35 LSB lanes can be targeted in this particular parameterization.
It directly targets far fewer planes than the hundreds of six-gate
equivalents missing from the budget. A promising follow-up would need
shared/multi-bit structure learned much earlier than this perturbation,
or a different circuit architecture. This statement is specific to the
constrained experiment, not a bound for general FeMoCo.
