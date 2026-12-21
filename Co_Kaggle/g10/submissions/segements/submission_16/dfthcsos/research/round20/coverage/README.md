# Rank and cross-span diagnostic

For the fixed FeMoCo packed Gram target T, let P project onto an enclosing union of the decoded quadratic orbital rows. Even with arbitrary PSD coefficients across every group, the squared error of a rank-k fit supported on P is at least

    2 ||(I-P) T P||_F² + ||(I-P) T (I-P)||_F²
      + sum_{i>k} lambda_i(PTP)².

The bound uses the positive spectrum and orthogonality of the block errors. The pivoted thin QR can retain arbitrary extra columns for dependent rows; this only enlarges the relaxation. This also means the different padded QR spaces aren't necessarily nested: don't interpret small differences between their lower bounds as actual changes in exact row-span coverage.

| Decoded inputs | Fit E2, Ha | Relaxed E2 floor at rank 300, Ha | Inside–outside coupling, Ha | Both axes outside, Ha |
|---|---:|---:|---:|---:|
| R18 refit15 | 2.235495 | 1.262033 | 1.215398 | 0.339904 |
| R19 copy/completed | 2.097698 | 1.256502 | 1.206739 | 0.350110 |
| R19 hybrid continuation | 2.085491 | 1.270568 | 1.219871 | 0.355327 |
| All three pools, duplicate rows removed, groups entirely ignored | — | **1.291845** | 1.245064 | 0.344499 |

All relaxed floors miss 0.020 Ha. On the pooled screen, 92.9% of the squared outside error is coupling between an enclosed direction and an unrepresented one, rather than a block with both axes outside. The rank cap adds less than a microhartree to this pooled floor. Simply regrouping/combining the three existing word pools or increasing the fitted rank within them cannot meet the chemistry gate. Try novel orbital rows that cover the missing side of those couplings, then separately test within-group realizability with the R19 witness. This screen does not constrain an untested orbital pool or report an official score.

Reproduce with the pinned S14 archive and the R18 15-sweep, R19 copy-completed J8, and R19 continued hybrid diagnostics in that order. Input archive hashes and QR checks are in the receipt. Use the same scoring imports and numeric environment as Round 19.

    python -m unittest -v test_union_rank
    python union_rank.py S14.npz union-rank.json refit15.npz copy-completed.npz hybrid-continuation.npz

## Missing-direction probe

On the continued R19 hybrid alone, take the top 48 left singular directions of ((I-P)TP), unpack each into a symmetric orbital matrix, and propose the two extreme eigenvectors per direction. Compare 96 proposals with 96 seeded isotropic vectors, at both continuous and native six-bit precision, keeping the original union.

| 96 extra rows | Relaxed rank-300 E2 floor |
|---|---:|
| None | 1.306288 Ha |
| Random, six bit | 1.264789 Ha |
| Missing-block guided, six bit | **1.010363 Ha** |
| Random, continuous | 1.268204 Ha |
| Missing-block guided, continuous | 1.008797 Ha |

The guided b6 pool has a **20.1% lower relaxed floor** than the equal-size b6 control. This is improved span coverage, not a realizable group fit. There is only 0.001566 Ha difference from the continuous guided case in this relaxation; higher precision is not the main limiting factor here.

Then put guided/random proposals at the *same* 24 or 96 duplicate slots (all first representatives retained), so the array shape stays 20/31/15. Tested J7/J8 exact static layouts reject even the 24-row guided arm: best was J8 2,162 T/pass, versus **1,566 T/pass** allowed at the optimistic normalization floor. The 96-row guided arm is likewise over budget. Don't run expensive coefficient refits on these billed layouts. Next, marry the missing-block objective to a lookup-native chart, rather than lowering the chemistry relaxation with free-form row insertions. These resource results are for the tested dispatches, not a general compiler lower bound.

    python cross_probe.py S14.npz hybrid-continuation.npz cross-probe.json --bills

The resource probe imports the R13 six-bit exact static cost routine; it does not emit a circuit or run the full verifier.
