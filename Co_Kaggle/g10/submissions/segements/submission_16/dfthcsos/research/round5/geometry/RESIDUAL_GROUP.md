# Round 5: exact residual-coupling orbital selection

This test stays on the supplied 76-orbital FeMoCo target, fixed shifts,
Submission 14 Givens chart, and R24/B25/C18. The two-body limit is 0.020 Ha.
An exact word E2 diagnostic is not a full chemistry/circuit acceptance.

## Method and controls

For group basis (Q) with orthonormal rows in the packed molecular
pair space, set (B=QRQ^T), where (R) is the target remainder after
the other groups. A fresh normalized, orthogonalized decoded word
projector (q) creates a block
`[[B, QRq], [(QRq)^T, q^TRq]]`. Ranking by the diagonal term alone
can miss directions whose interaction with the group is large. The
increase in **signed** squared projected Frobenius energy from adding
that atom is `2 ||QRq||² + (qᵀRq)²`. It only screens a beam; the
selected extension instead maximizes the squared positive eigenvalues
in the best rank-C PSD projection of the augmented block. Exact
molecular scoring is still used to accept the completed candidate.

This is not joint diagonalization of pre-grouped spectral modes.
A group is made of nonorthogonal orbital projectors culled from the
current residual proposals. Every control uses the same standard
two-pass linked diagonal/cross pursuit and exact best-group refit:

- **Base:** existing candidate bank.
- **Trace:** base plus one candidate assembled by the diagonal-only
  atom criterion from the same quantized bank pooled across starts.
- **Coupling:** base plus one candidate from that same pool that ranks
  projected off-block energy before evaluating the exact PSD gain.

One candidate is added in each new arm. All starts use seed 839; the exact
residual trajectory may diverge if a new candidate wins. No external
factorization is read. The fixture checks that a lower-diagonal atom
with strong within-group coupling can beat the trace choice and that
the incremental Gram calculation agrees with a dense exact PSD refit.

## Reproduction

Let `S14` point to the official Submission 14 archive, `R3_FIT` to
the Round 3 fit scripts, `V` to the official package parent, and `R5`
to this directory. Hydrate and hash-check the official FCIDUMP first.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$R3_FIT:$V${PYTHONPATH:+:$PYTHONPATH}"
python "$R5/residual_group.py" --selftest
python "$R5/residual_group.py" --source "$S14" --out "$OUT" --sweeps 2 --bits 6
python "$R3_FIT/check_compact_words.py" --out "$OUT/official-words.json" "$OUT/"*.npz
```

## Result

| Candidate arm | E2 after first pass (Ha) | E2 after second pass (Ha) |
|---|---:|---:|
| Base | 4.320565755 | 2.643387774 |
| Trace | 4.320565755 | 2.643387774 |
| Coupling | 3.961520346 | 2.765530362 |

The extra trace-only candidate never displaced a supplied proposal;
its final factor archive is byte-identical to base. The coupling arm
won 5 group selections, improved the first whole pass by **8.31%**, but
regressed the final same-budget result by **4.62%**. The second pass
could refine the base geometry more effectively, so exact local gains
are not a reliable proxy for the best cyclic initialization here. This
does not rule out a different atom bank or non-greedy multi-group objective.

The unchanged official word-only evaluator independently gave
2.643387774285636 and 2.765530361705104 Ha, respectively, agreeing with
packed errors within 1.5e-14 Ha. Both miss 0.020 Ha by more than 132×.
Reference one-body values in this diagnostic are placeholders; only E2
agreement and rejection are established. No circuit was generated or scored.

See `geometry_receipt.json` for word digests, exact parity and both traces.

A fixed-dictionary union diagnostic forgot grouping and granted the fit
the entire orbital-projector span as one PSD block. The relaxed E2
floor was **0.787657 Ha** (span rank 595) for base and **0.853445 Ha**
(rank 588) for coupling. The coupling run loses some global support
even though its first-pass local gains are better. The relaxed floor
is necessary only and does not isolate a particular missing direction.
Run `union_diagnostic.py --source "$S14" --out "$OUT/union-diagnostic.json" "$OUT/base.npz" "$OUT/coupling.npz"`
to reproduce `union-diagnostic.json`.
