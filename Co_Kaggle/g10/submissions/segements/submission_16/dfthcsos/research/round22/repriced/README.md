# Repricing the overbooked cohort and testing old chemistry cuts

Pinned input SHA-256 `5141d25dd7963cd84c486409e32090b8444f01f42a614eeba433e1f44333acc2`, the [Round 22 overbook geometry](../diverse/README.md). Previously it missed the λ=52 planning limit (1,298 versus 1,251 T/pass in stock compilation). The [bounded basis compiler](../dispatch/bounded_mixed.py) measures and emits **1,204 T/pass** at Q128, passing all 81,920 independent dirty XOR and undo checks. This beats the stock bill by 94 T/pass, leaves 47 T/pass of scenario headroom, and was not inferred from other tables.

Apply five forward PSD coefficient sweeps, matching the earlier price and frozen controls. The unchanged word kernel gives **1.527195517 Ha** (rank 259) versus **1.552106373 Ha** (rank 257) for ordinary price, and **1.581353261 Ha** frozen. That is a 1.60% improvement over the equally continued former best. An independent emission on the continued archive again verifies **1,204 T/pass**. Its scenario score is 109,956,600 at hypothetical λeff=52, with scored Q381. This is a geometry seed, not a submission promotion: the molecular error and the earlier fixed-geometry witness still exceed 0.020 Ha.

Reproduce with unchanged S14 and the round's saved raw overbook archive:

    python bounded_mixed.py overbook.npz overbook-basis --order 3 --check
    python exact_refit.py S14.npz overbook.npz overbook-forward --sweeps 5
    python bounded_mixed.py overbook-forward/diagnostic.npz overbook-forward-basis --order 3 --check

## Old witness screening applied to new groups

A cached symmetric witness W (built by the same shifted signed-block projection as Round 19) can be checked against new groups. Let e be the largest positive eigenvalue of any compression of W to an entire candidate group's decoded packed span. Then any PSD fit M from those groups has inner product with W ≤ e tr(M). If its Frobenius error from target H is ≤t, the trace and inner product inequalities imply

    e ≥ (<W,H> − t ||W||_F)/(tr(H)+sqrt(d)t).

This is only a conservative rejection test with a floating guard. Retain all thin QR columns, including near-null directions. The old span shift acts on the old union, not the identity when evaluated on new groups. Evaluate cross-row combinations, not just rowwise quadratic scores.

| 48-sweep witness | Minimum positive compression to escape at 0.020 Ha | Other archives evaluated |
|---|---:|---|
| R19 hybrid | 0.065034 Ha | R22 price and overbook both 0.274633 Ha, not rejected |
| R22 ordinary-price paired winner | 0.017487 Ha | R22 overbook 0.111464, R21 wide 0.037475, not rejected |
| R22 overbook | 0.016130 Ha | R22 ordinary-price paired winner 0.053321, not rejected |

Each witness rejects its own geometry. The compact neighbor controls escape despite being poor fits: this small bank is **not** a sufficient screen or meaningful chemistry ranking on its own. Use it as an inexpensive extra cut when scoring batches of candidate group sets; still run a fresh group-aware witness on promising geometry. The tiny cross-row and new-span counterexamples are tested.

    python -m unittest -v test_reuse_cut
    python reuse_cut.py S14.npz R19-hybrid.npz cut-reuse.json R22-paired.npz overbook.npz --sweeps 48
    python reuse_cut.py S14.npz R22-paired.npz cut-reuse-paired.json overbook.npz R21-wide.npz --sweeps 48
    python reuse_cut.py S14.npz overbook.npz cut-reuse-overbook.json R22-paired.npz --sweeps 48
