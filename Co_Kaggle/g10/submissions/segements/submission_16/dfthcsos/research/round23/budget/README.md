# Use the actual bounded rebase to admit new FeMoCo group geometries

Round 22's repriced overbook seed already passes the λ=52 **scenario** lookup cap of 1251 T/pass with existing words, although stock compilation is above it. Start every arm from that identical seed (SHA-256 `51495873914f909e96d6e592d698b4052d1035589417c2247e225dd033f92a09`; 1.527195517 Ha, stock 1298, bounded-order-3 J8 1204). The comparison asks whether spending the next 47 exact dispatch T/pass can exploit different *molecular* geometry.

- Same R/B/C=20/31/15, same width-4 cross-residual Ritz seed pool, same fixed order by initial missing-cross-block energy, and one coefficient block fit after each of 20 visits. Protect 29 of 31 existing row slots using the projected-channel pivot. Enumerate two replacements jointly using the same fixed-rank local PSD improvement test.
- For each shortlisted positive pair, consider both address assignments and both signs of each physical orbital (eight layouts in total before duplicates). Restore each encoding's own dead angles, never the active angles or first 76 words. Stock native pricing selects up to the two lowest stock layouts per pair for **both** matched search arms. This makes the comparison about pricing rather than broader candidate exposure.
- Calibrated stock estimates the dispatch as `stock − 94`, so both arms start at exactly the same billed 1204. Exact pricing uses the Round 22 bounded order-3 per-batch rebase, with unchanged batches cached on exact deltas. One geometry is chosen by joint E2² gain minus 0.0004 Ha² per positive incremental *admission* T, subject to a hard scenario cap in that arm's pricing. The strength of a proposed result is checked against the unchanged molecular word kernel and the actual emitted dirty lookup, not just its screening cost or Hamming distance.

All resource results below assume the fixed scenario Q=381, Qangle=128, and λ=52. No candidate reaches E2≤0.020 Ha or was promoted; no actual fitted normalization or full submission score is claimed.

## Reproduce

Use the unchanged S14 source and the pinned Round 22 [repriced continuation](../../round22/repriced/README.md). Add the common quantized pursuit/R13 bills environment, Round 22 diverse and dispatch, Round 16 native, Round 19 witness, Round 20 coupling, and Round 21 controls directories to Python path. To independently emit, use the Round 22 bounded rebase CLI, or the Round 23 root iterative rebase CLI where noted. Keep NumPy/BLAS single-threaded as in earlier receipts.

    python -m unittest -v test_rebase_acceptance
    python rebase_acceptance.py S14.npz overbook-forward.npz matched
    python bounded_mixed.py matched/surrogate.npz surrogate-exact --order 3 --check
    python bounded_mixed.py matched/rebased.npz rebased-exact --order 3 --check

## Measured matched admission results

| Pricing policy | Word E2 (Ha), after one visit/group | Assembled rank | New rows/groups | Raw J8 T/pass | Independently measured order-3 J8 T/pass |
|---|---:|---:|---:|---:|---:|
| Frozen | 1.523798587 | 259 | 0/0 | 1298 | 1204 |
| Calibrated stock | 1.516150756 | 261 | 4/2 | 1333 | 1229 |
| Exact bounded rebase | **1.510012211** | **263** | **6/3** | 1366 | **1249** |

The initial group (1) takes an identical move in both search arms. With that state still identical, group **14** is the smallest decisive counterexample to a fixed rebate: 12 of its 20 candidate layouts fit only under exact rebasing, while calibrated stock admitted none. Exact admitted one pair at **1246 T/pass**; its raw 1358 minus the baseline discount 94 predicts **1264** and would reject it. Following that move, both policies also make a change in group 4 under their own current fit. Exact pricing yields a 0.405% chemistry improvement over calibrated stock and 0.905% over frozen on the matched visit count. Exact pricing did not make the entire search cheap or solve chemistry: the matched arms each stock-screened 808 layouts, the exact arm repriced 202 shortlisted ones, and most later groups still had no admissible layout. The current ranking method is one greedy trajectory and claims no global geometry or dispatch optimum.

Both nonfrozen emissions independently passed **81,920** lookup XOR/padding/undo applications. The exact branch's words had a further fixed-geometry compilation saving with the Round 23 iterative basis: **1249→1238 T/pass** at Q128, another 81,920 checks. That second method was not used for admission, so it is a separate after-fitting result, not an unfair bonus in the matched decision table.

    python iterated_basis.py matched/rebased.npz iterative --order 3 --check

The separate symbolic support floor on the admitted geometry is **1.123327437 Ha**. The 12-sweep group-witness combined floor is 1.057383318 Ha (dominated by the enclosing-span screen at that accuracy). Both reject the fixed geometry against 0.020 Ha and quantify why a compiler improvement alone cannot promote this result.

    python decoded_support.py S14.npz support.json matched/rebased.npz
    python group_witness.py S14.npz matched/rebased.npz witness.json --sweeps 12

## Matched continued fit and wider sensitivity

Five equal forward coefficient sweeps on each locked geometry give **1.498292177 Ha** (exact admission, assembled rank 263) versus **1.505416011 Ha** (calibrated stock, rank 261) and **1.513791855 Ha** (frozen, rank 259). Exact pricing is 0.473% better than the matched calibrated control after the extra sweeps. The continued exact branch uses the identical angle array, whose int64-byte SHA-256 is `54b0bfc88c96bdc97897e3097683dbee548ff00a8fa173cfc0610be53c5072f6`. The Round 23 iterative emitter verifies **1238 T/pass** again. At hypothetical λ=52 the resulting resource scenario is 111,303,816, not a measured full score.

A separate sensitivity enlarges both the chemistry shortlist (10→12 pairs) and the layouts repriced (2→8): it chooses a different second pair, reaching **1.510139795 Ha** after its one visit at calibrated exact order-3 scenario cost **1247 T/pass**. This exact static bill was not independently emitted, and neither tuning change can be credited separately. It doesn't improve the main chemistry result despite costing more iterations; after a locally stronger second pair, a later positive geometry change wasn't admitted. The result is a warning against assuming a larger local greedy slate dominates.

    python rebase_acceptance.py S14.npz overbook-forward.npz wider --pairs 12 --layouts 8 --arms rebased
    for arm in frozen surrogate rebased; do
      python exact_refit.py S14.npz "matched/$arm.npz" "continue-$arm" --sweeps 5
    done
    python iterated_basis.py continue-rebased/diagnostic.npz final --order 3 --check
