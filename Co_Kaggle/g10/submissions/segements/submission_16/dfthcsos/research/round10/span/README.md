# Append-only lower bound on the compact FeMoCo dictionary

Keeping the existing orbital dictionary and adding a handful of groups
cannot close its chemistry gap. On R9's budget-feasible R27/B23/C16
adaptive dictionary, any append-only fix needs **at least 261 new
independent packed-pair directions**, even if they can be arbitrary real
vectors with unrestricted signed coefficients. This is a fixed-dictionary
numerical lower bound, not a bound for replacing/retraining orbitals or
for every circuit architecture.

Let (T) be the fixed shifted molecular pair Gram target and (Q)
an orthonormal basis containing all incumbent packed orbital products.
Let (P=I-QQ^T). If the span of a new reconstruction (W) extends
(Q) by at most (k) independent directions, (mathrm{rank}(PW)le k).
Projection contracts Frobenius norm; the best unrestricted rank-(k)
approximation to (PT) has residual equal to the singular tail. Hence
(|T-W|_Fge|P(T-W)|_Fge(sum_{j>k}sigma_j(PT)^2)^{1/2}).
No assumption of grouped, nonnegative, low-bit, or representable
appended vectors enters the bound. QR keeps all columns including
possible redundant directions to favor the relaxation. We also evaluate
an explicit signed full-span refit with leading projected covariance
vectors to bracket this lower bound, without claiming physical realizability.

| Dictionary | Original signed union floor (Ha) | Lower bound with +64 directions (Ha) | Lower bound with +200 (Ha) | Necessary new directions at E2 ≤0.020 Ha |
|---|---:|---:|---:|---:|
| Unconstrained control | 1.001296 | 0.226972 | 0.033832 | 246 |
| Early low3 K0 | 3.490858 | 0.315942 | 0.043413 | 265 |
| Adaptive low3 K0 | 2.885061 | 0.302091 | 0.040772 | **261** |

The adaptive result is useful, but it does not license a few corrective
orbital rows on top. Prioritize changing where the incumbent dictionary
spends its directions. A single physical orbital row contributes at most
one packed-pair direction; this does not convert the bound into a gate
count. For illustration, the 621-row dictionary would need at least 882
rows if every existing row were literally kept and all new rows supplied
independent directions.

## Reproduce

Use the untouched S14 and official FCIDUMP, the R9 [early-template
environment](../../round9/template/EARLY_XOR_TEMPLATES.md) and its
control, low3 K0 and adaptive low3 NPZ files. Set the same PYTHONPATH as
that experiment.

```bash
HERE="$P/research/round10/span"
python "$HERE/test_append_frontier.py"
python "$HERE/append_frontier.py" "$S14" "$OUT/span-receipt.json" \
    "$OUT/adapted-low3.npz" "$OUT/m7-k0/diagnostic.npz" "$OUT/m0-k0/diagnostic.npz"
```

[Measured spectral bounds and pinned inputs](receipt.json).

For adaptive low3, the residual lower bound is 0.020077875 Ha at 260
and 0.019823223 Ha at 261. Passing this residual-tail test at 261 is
necessary only; it is not a constructive witness at the gate.

Applied independently to the new two-sweep diverse R10 dictionary,
the same bound drops to [247 necessary new directions](reseed-receipt.json)
if that new dictionary were itself held fixed. This sanity check supports
altering the incumbent geometry, not committing to a large append stage.
