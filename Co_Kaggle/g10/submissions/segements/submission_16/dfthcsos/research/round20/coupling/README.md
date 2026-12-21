# Round 20: global target-response regrouping

On the exact six-bit R20/B31/C15 FeMoCo archive, we first test global
repartitioning of the **same 620 two-body rows**. No molecular source,
one-body word, verifier, angle precision, or shape is changed. The previous
pairwise exchange experiment does not make this move: each group in the new
arms is simultaneously replaced using a capacity-constrained assignment.

1. In packed pair space F=U diag(s) Vᵀ, assemble the ridge dual
   D=U diag(s/(s²+ridge)); evaluate D(VᵀHV)Dᵀ for target H and for the
   residual of the saved 15-sweep coefficients.
2. Square entries, remove self-edges and combine normalized target (35%)
   and residual (65%) affinities. Spectrally embed the normalized graph.
   Cluster with an exact 31-slots-per-group Hungarian assignment, then
   permute labels and addresses to keep as many original slots as possible.
   Test zero and two penalties on leaving the incumbent group. The penalties
   are imposed in the graph embedding, **not** optimized using chemistry.
3. All arms use the same zero initialization, group count, channel rank
   and five exact cyclic PSD refits before independent official *word-kernel*
   E2. Screen with the unchanged group-aware PSD witness. Lookup counts
   listed here are from the fixed native layout bill; they are not whole
   submission verifier scores.

| Grouping | Rows moved | Graph weight kept | E2 (Ha) | PSD floor (Ha) | J8 T/pass |
|---|---:|---:|---:|---:|---:|
| Frozen | 0 | 9.80% | **2.33936** | 2.05055 | **1061** |
| No incumbent penalty | 489 | 39.97% | 5.16901 | 4.12356 | 1141 |
| Penalty 0.18 | 424 | 39.40% | 4.75265 | 3.22759 | 1137 |
| Penalty 0.38 | 344 | 36.30% | 4.55172 | 2.82099 | 1133 |

Each alternative changes all 20 groups. All fit the J8 λeff=52 scenario angle
budget of 1251 T/pass with 128 ANGLE qubits. Preserving four times as much
graph affinity **worsens** chemistry substantially despite unchanged global
atom span. Affinity is a misleading surrogate: strong terms in the incumbent
group *jointly* reproduce molecular channels, and relocating one row can
erase part of a channel without opening a useful replacement. The constrained
PSD witness confirms this is not just slower coefficient convergence.
The 1.31819 Ha figure in the receipt is a numerical truncated-SVD span
estimate, not the group-aware rejection certificate.

See [spectral-partition.json](spectral-partition.json) for exact values, the
matched trace, input/output SHA-256, resources and witness sweep. S14 and the
R18 frozen 15-sweep b6 archive are pinned by digest there.

## Reproduce

Use the [R16 setup](../../round16/general/README.md) and add
`round19/witness` to PYTHONPATH. Set `R20_15` to the [Round 18 exact
15-sweep archive](../../round18/tails/README.md).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
python response_partition.py --test
python response_partition.py --source "$S14" --exact "$R20_15" --out "$OUT/spectral"
```

## Preserve channel cores, then reopen couplings across every group

The equally sized follow-up replaces the failed affinity objective with an
explicit local relaxed-E2 gain. First pivot 24 rows per group that retain the
saved group's strongest physical channels. This uses orthogonalized packed
features and the old physical channel projections, not unstable individual
weight magnitudes. Fit these cores and, at each of seven rounds, evaluate a
proposed atom's orthogonalized new direction in **each** group against the
current molecular matrix residual. Score its squared cross-block interaction
plus its positive diagonal contribution. Use a Hungarian assignment to give
each group one distinct new row in each round, rebuild the PSD weights, and
recompute the residual before the next simultaneous assignment. Candidate
words come from the union of the original R20 atlas, the independently built
R22 atlas, and the budgeted dense-price atlas (1,447 distinct b6 word rows).
The finite library's enlarged untruncated-QR span still has a float64
chemistry lower bound of 0.7943 Ha; more geometry outside this library is
needed for the 0.020 Ha gate.

Cold restart both complete shapes from zeros and run the same five PSD
sweeps. The cross-assign experiment changes **138 rows in all 20 groups**,
including 78 words found only in the two additional atlases. It lowers exact
word-kernel E2 to **1.882366396 Ha**, down **19.54%** from the equally refit
frozen control (2.339364564 Ha). Its measured group-aware PSD bound is still
**1.142421 Ha**, so it fails chemistry rather than advancing to full verification.
The initial J8 count is 1251 T/pass. Native inactive-word completion gives
**1142 T/pass at 128 ANGLE qubits**, a conditional 107,499,912 resource score
at λeff=52, with numerically unchanged decoded orbitals and exactly unchanged
E2. All ten emitted circuits pass **81,920 dirty-input XOR and undo
applications**. There is no official score for this diagnostic. The controls
differentiate global destructive repartitioning from simultaneous
core-preserving reassignment, and favor collecting genuinely new compact
orbital families over applying the old graph objective more aggressively.

See [core response](core-response.json), [native completion receipt](core-completion.json)
and [lookup checks](core-completion.log). Set the auxiliary checkpoint variables
to [R17 R22 α=.06, pair=.5 J8](../../round17/aspect/README.md) and
[R18 J8 dense-price completion](../../round18/dense/README.md), respectively.

```bash
python core_response_assign.py --test
python core_response_assign.py --source "$S14" --exact "$R20_15" \
    --pool "$R22_J8" "$DENSE_PRICE_J8" --out "$OUT/core"
python "$R/round16/general/native_completion.py" "$OUT/core/core-cross.npz" \
    "$OUT/core-completed" --check --js 8
```
