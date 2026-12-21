# R28: separate missing span, missing interactions, and channel truncation

Pinned input: the R27 exact physical R33/B59/C28 b7 chart, SHA-256
`8b087145d8783d685fd5c5bf03237a430e8cf2ea3dc76dbf9f1d500be6d2ca51`.
These tests decode the stored words with the candidate's actual orbital tree
and check their equality to stored physical vectors. They use the unchanged
S14 chemistry target, not a rescaled surrogate.

**Missing interactions matter in addition to missing span.** An unrestricted
fit in the full union has a **0.054086623 Ha** residual floor. With the rows
assigned to their existing groups and even unlimited within-group PSD rank,
the best individual cross-partition test reaches **0.066336831 Ha**. Combining
four complementary cross cuts gives **0.079539288 Ha**. The increase comes from
components that the union spans but no current group can reproduce. This is
a bound for frozen groups, not a no-go result for fresh or jointly moved rays.

## Cross blocks and a joint witness

With all packed pair rays embedded in a common orthonormal envelope $Q$,
write $h=Q^THQ$. Partition the groups into $A,B$. Choose $U$ perpendicular
to every group in $B$ and $V$ perpendicular to every group in $A$, in the
coordinates of $Q$. Then $U^TMV=0$ for any model that is the sum of
group-supported matrices. Hence the symmetric part of
$U(U^ThV)V^T$ is a witness. Use alternating, contiguous, data-dependent
Fiedler, and seeded dispersed cuts. Fit the linear combination by a small Gram
system, with the union-complement residual as an orthogonal witness. Check each
group's largest restricted eigenvalue and subtract a conservative identity
shift before the Frobenius dual bound. A 3-dimensional fixture with cross terms
0.6 and perpendicular term 0.7 has exact lower bound
$\sqrt{2(0.6)^2+(0.7)^2}=1.1$, reproduced with the same code.
This is a numerical rejection screen, not an interval certificate.

## Equal-work channel counts

Keep the geometry, all angle words, and number of coefficient sweeps fixed.
Cache cross-group contractions in the local orthonormal bases and solve the
rank-capped PSD block problem exactly at each coordinate visit. Compare a
non-rank-limiting C59 control with the original C28. Five matched sweeps have:

| C | exact E2 (Ha) | Cost at same incumbent lambda (M; scenario) |
|---:|---:|---:|
| 20 | 0.154160317 | 561.647 |
| 24 | 0.148889575 | 575.016 |
| 28 | 0.147431626 | 588.340 |
| 32 | 0.147064920 | 606.697 |
| 40 | 0.146891509 | 633.572 |
| 48 | 0.146886557 | 660.448 |
| 59 | 0.146886557 | 697.352 |

Removing the channel cap recovers only **0.000545069 Ha**, less than 0.4% of
the R27 error, and increases the fixed preparation cost. C24 may be worth
using as a controlled cost trade if a future geometry is resource-tight, but
is not a chemistry fix; neither it nor increased C was promoted. Exact T and
Q reuse the unchanged emitted lookup counts and recompute the organizer's
state-prep/Givens terms; E1 and lambda must be remeasured if actual coefficients
are adopted. The rank-1/rank-2 toy independently checks the capped update.

## Reproduce

From the same Python environment as previous rounds, place
`quantized_pursuit.py` and the unmodified organizer verifier on the import path.
Use the archive above and R27's [measured lookup resource receipt](../../round27/final/exact.json).

```sh
python multicut.py "$S14" "$R27_PHYSICAL" r33-multicut.json
python channel_frontier.py "$S14" "$R27_PHYSICAL" "$R27_EXACT_RECEIPT" r33-channel-frontier.json
```

[Cross-cut receipt](r33-multicut.json) · [Channel-count receipt](r33-channel-frontier.json)

The prior signed-block witness (four sweeps) was also replayed with the
candidate's tree; it stayed at the union floor (0.054086623 Ha). This is a
same-input comparison, not a claim that more prior sweeps cannot improve it.
[Prior-method comparator](r33-existing-witness.json).

## Same screen on the new B63 geometry

The fixed old/new-row B63 local arm lowers the union floor from 0.054086623 to
**0.047382526 Ha** and the combined cut floor from 0.079539288 to
**0.071459092 Ha**. This diagnoses progress in both coverage and cross-group
interactions. However, the optimistic extension quota still requires 86
additional ideal independent directions if the B63 layout stays frozen. This
also rules out changing only 85 existing rows: the bound would already fail
when generously allowed to keep every discarded row as well as its replacement.

[New B63 cross-cut receipt](b63-local-multicut.json) · [B63 extension quota](b63-local-quota.json).

On independently adapted B69/C28 (same orbital tree and rows reused by the
C24 winner), the union floor falls further to **0.037332905 Ha**, and the
multi-cut group floor to **0.059911762 Ha**. At least **59** new ideal directions
must be introduced before the generous append-only relaxation can hit the
gate; for 58 the floor is **0.020167187 Ha**. This rules out changing a handful
of isolated rays on the current group chart; it does not rule out a coupled
reconstruction or a sufficiently large alternative geometry.
[B69 cross-cut receipt](b69-adapt-multicut.json) · [B69 extension quota](b69-adapt-quota.json).
