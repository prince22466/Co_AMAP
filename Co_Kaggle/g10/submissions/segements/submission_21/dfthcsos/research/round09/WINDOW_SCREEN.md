# S21 FeMoCo: adjacent-address and window difference lookups

This is a fixed-data architecture screen, not an official score or circuit speedup. It uses the official five-angle batch deltas of the supplied 7-bit S21 chemistry table. All **18,270 adjacent addresses** across the 15 lanes changed their 35-bit packed word (322,771 bit transitions, mean 17.67). A constant run encoding has no repeated rows to exploit.

## Tested architecture

Split the 11-bit address into a high window index and k low bits (k=3 through 10). Subtract each window's first word by XOR; per-window constants can be written by a high-only table. Choose a tree of centered windows: exact output is the centered root low lookup plus the XOR of edge differences selected when the high address is in each child subtree. Factoring each edge's vector table over GF(2) costs one high-selector × low-function product per independent output word direction, allowing arbitrary free CNOTs. Kruskal minimizes this mixed-product count for the chosen window size, with a final incomplete window restricted to be a leaf; compare adjacent-window chaining. The completion outside this last leaf's domain equals the parent's centered table there, so it requires no output on invalid addresses beyond the chosen extension. Every low/input row of every proper-domain window is reconstructed and compared independently from its tree and rank decomposition.

For the full ANF-bank count, build all low monomial predicates and all high monomials needed for the observed high prefix. Prepare arbitrary low/high selector predicates as linear combinations into two temporary bits, accumulate a clean mixed product to the output word via CNOT, and erase it by measurement with controlled phase correction from its still-live two controls. Release cached monomials in reverse. The extra three live wires are the two controls and the product. This yields a constructive Toffoli *estimate*, not a compiled quantum circuit. Input targets are never controls; a correct implementation XORs onto arbitrary target words. No official or quantum phase regression was run because no screened candidate met budget.

| Case | Products per pass | Scratch |
|---|---:|---:|
| Verified R04 | 3,556 | ≤82 |
| Required for 15× at current chemistry | ≤2,682 | ≤82 |
| Best tested tree with necessary low monomials only, high computation free | 5,504 | width ignored |
| Best tested full bank that fits (k=6) | 8,453 | 74 |
| Best tested full bank ignoring width (k=8) | 5,519 | 251 |

At k=8 the mixed-edge count is 1,799; even if all nonlinear low functions could be made at their dimension bound of 1,710 products and high functions were free, that two-stage architecture still exceeds 2,682. The emitter-free bounds above are not universal: shared products across edges, alternative low-function synthesizers for k=9 or 10, and other address organizations are not ruled out.

The receipt gives per-lane counts, adjacent changes, exact reconstruction checks, and sparse-patch counts for affine-within-window and previous-window-plus-modal-offset predictors. Those patch counts are word mismatches, **not** Toffoli counts. The chosen search matched all 1,219 addresses × 15 lanes × 8 widths. The incumbent is unchanged.

## Reproduce

From the repository root with the official verifier importable:

```bash
G10=Co_Kaggle/g10
PKG="$G10/competition_material/google-verifiable-quantum-circuit-compilation"
S21="$G10/submissions/segements/submission_21/dfthcsos"
PYTHONPATH="$PKG" python "$S21/research/round09/window_screen.py" --candidate "$S21" > window-screen.json
```


## Bounded second-level test for k=9 and 10

The low-function dimension alone leaves headroom for k=9 or 10, so a second
window tree was tested instead of declaring these cuts impossible. For each
outer width, try every full-window parent for the partial leaf and every
nontrivial inner contiguous split from 1 to k−1. The inner vector table is
the concatenation of centered outer-window words, linearly equivalent to
the union of required outer low predicates and root output (up to constants).
Its exact tree mixed-product cost uses ranks of the joint vector words and
a full low/high monomial bank at the inner level. Even making the outer high
predicates, width correction, and cleanup of the inner function free, the
counts are **5,892/pass** at outer k=9 and **5,965/pass** at k=10; allowing
outer widths to vary per lane still gives 5,892/pass. These are counts for
this constructed architecture only. Run `nested_window.py` with the same
`--candidate` argument as the first screen (keep `window_screen.py` alongside).
