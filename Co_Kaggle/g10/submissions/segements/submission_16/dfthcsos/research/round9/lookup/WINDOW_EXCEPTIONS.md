# Round 9: exact endpoint budget for window exceptions

This is a fixed FeMoCo R27/B23/C16 diagnostic on the same archives as Round 8.
No new factorization, no official acceptance, and no fit to another entry.
The 30× threshold used below is **111,853,319.61051792** at hypothetical
λ_eff=52. That λ is a scenario, not the normalization of these diagnostic
tables. Exact lookup costs include unchanged official padding and duplicate
top-bit gauge. The score proxy includes the fixed official preparation and
Givens term, two lookup passes, and scored Q. 

## Construction and bound

For one output bit let F(h,l) be its truth table after splitting the
10-bit address into 4-bit high (window) and 6-bit low addresses. The mixed ANF
matrix has the same binary rank as the double-anchored truth table on
nonzero indices:

`A(h,l) = F(h,l) XOR F(h,0) XOR F(0,l) XOR F(0,0)`.

Indeed the two restricted Boolean-lattice zeta transforms on the high
and low indices are invertible. This lets a rank counter work directly
on 64-bit rows. Patching one high window changes its mixed matrix by
an outer product, including window zero (the same row change then
appears in all nonzero high rows). The rank moves by at most 1; the
unbanked paired-rank recipe pays ceil(rank/2) for that output, so that
part of its bill moves by at most 1 Toffoli. This bound is for the
fixed raw independent-gauge coordinates. Extra exact output-plane
compression in the emitter can only reduce the total used by our search.

Let the original batch words be X[k] and the actual lookup words be
D[k]=X[k] XOR X[k−1], with X[−1]=0. Apply the same XOR correction in
one lane and same window and bit plane to every X[k] in a contiguous
half-open interval [a,e). Then only D[a] and D[e] can change (the latter
only when e is a real batch). All interior changes cancel. Thus the
cost ceiling per exception is 2 forward Toffolis **independent of
chain length**, and can be zero when both affected ranks land in the
same paired-rank bucket. One of the duplicate gauge planes is restored
implicitly, not independent. Zero-padded angle columns and addresses
have no residual and are never edited.

The empirical screen compares deterministic independent full-window
restoration and adjacent coherent XOR patches of length up to three.
The latter uses per-address strict majority over native/projection
residuals so every accepted patch reduces Hamming distance. It uses
two stable greedy sweeps ranked by gain, charges only changed endpoint
ranks, and leaves each geometry fixed. Greedy is not a global optimum
and Hamming distance is not chemical error; measure both with the
official word evaluator and don't infer reachability from one fixture.

## Results

All cache widths, bit depths and template libraries are matched within a row.
E2 is the official word-only two-body error with original frozen weights. The
one-body words and λ are diagnostic. “Recovered” is the fraction of bit
mismatches against the native table removed by the budgeted corrections.

| Precision, library | Base forward T / E2 | Independent: forward T / recovered / E2 | Coherent: forward T / recovered / E2 |
|---|---:|---:|---:|
| b5, K3 | 1,275 / 20.588456 Ha | 1,348 / 17.02% / 17.980539 Ha | 1,348 / **21.89%** / **17.261039 Ha** |
| b6, K1 | 1,125 / 23.063655 Ha | 1,144 / 8.41% / **19.886450 Ha** | 1,144 / **10.06%** / 19.908215 Ha |

The coherent patches gain 4.00% E2 at the same modeled cost on b5, but
not on b6, even though Hamming recovery improves in both. The b5 and b6
coherent fits have ANGLE peaks 115/122, scored Q 368/375, and cost proxies
111,830,784 / 111,852,000. Testing Shannon splits of one to three bits
shows no better proxy at these Q values on either control; see receipt.
For b5/b6, 337/248 greedy patches spanned three original batches without
touching interior deltas. Both coherent tables passed every address
through all 11 emitted circuits with four dirty input patterns and two
applications (180,224 cases per table). An additional 72 synthetic
truth/Möbius tests verified the rank calculation and the rank-one change
bound. The E2 gate is 0.020 Ha, so even the b5 repair still misses by
over 860×; this is capacity evidence, not a scored 30× solution.

Future chemistry training can use these interval patches as native moves,
with chemistry-sensitive gain rather than Hamming gain. The opposite b6
rankings are a reason to do that, not a reason to weaken the gate.

[Machine receipt](receipt.json) · [Exhaustive run](run.log)

## Reproduce

Use the original hydrated verifier and the R8 shared-window dependency
path from `round8/budget/SHARED_WINDOWS.md`, add `round8/budget` to
PYTHONPATH, and point B5/B6 at pinned R6 diagnostics. Run:

```bash
python test_rank.py
python window_exceptions.py --emit --out receipt.json "$B5" "$B6"
```

With `--emit`, the coherent candidate for each precision is compiled,
written in the chosen scratch output parent, and tested exhaustively for
dirty-target XOR semantics, a second application, clean phase/workspace, and padded addresses.
Do not place the scratch KMB files in the submission tree.
