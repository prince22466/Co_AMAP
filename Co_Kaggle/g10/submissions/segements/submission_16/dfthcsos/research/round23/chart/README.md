# Four-index coupling patches and bridge charts

This is a fresh fixed-FeMoCo geometry at R20/B31/C15. Each ordered packed matrix entry is treated as a hyperedge whose vertices are its distinct physical indices (at most four); its weight is the squared matrix entry. Greedily grow 20 overlapping 12-coordinate patches using soft partial-completion credit for the 38,000 strongest edges, then retire exactly covered edge weights when opening the next patch. No eigenmode clustering, imported two-body rows, or additive individual-label bonus is used. Compare patches selected from the full target, the residual of a pinned overbook continuation, and a seeded random control.

Within each patch, keep 12 orthogonal axes and use the exact local target projected covariance increment to choose 19 signed polarization bridges. The axes are either physical-coordinate axes or the same axes transformed by one shared rank-two Givens plane rotation of 0.31 rad; the latter compresses a contraction of the target against its weighted diagonal labels. On the transformed arm the bridge routine sees the same candidate count, dimensions and target loss as on the control. The rot4 and rot6 arms confine the common rotation to the four or six highest off-diagonal-coupling physical indices within each patch.

All arms use three equal cyclic PSD sweeps; score E2 with the unchanged molecular word kernel after exact b6 decoding. Symbolic support bounds use the exact support mask from Round 21. Resource figures below are the native *static exact bill*, with selected rebased emissions separately tested. λ=52 is only a score-planning scenario.

| Patch source and chart | Continuous E2, Ha | b6 E2, Ha | Grouped support floor, Ha | Fitted rank | Native J8 T/pass |
|---|---:|---:|---:|---:|---:|
| Target, coordinate | 4.290599 | 4.290599 | 3.446377 | 300 | 1,187 |
| Target, full tilt | 4.314249 | 4.317105 | 3.406170 | 300 | 1,810 |
| Random, full tilt | 9.347312 | 9.347292 | 9.082076 | 300 | 1,910 |
| Residual, full tilt | 4.068595 | 4.077634 | 3.572399 | 292 | 1,854 |
| Target, rot4 | 4.293841 | 4.295678 | 3.433046 | 300 | 1,503 |
| Target, rot6 | 4.298368 | 4.299716 | 3.428116 | 300 | 1,576 |
| Residual, coordinate | **4.050458** | **4.050458** | 3.632069 | 285 | 1,192 |
| Residual, rot4 | 4.052873 | 4.055098 | 3.615028 | 292 | 1,507 |

Target vs seeded random with the same tilt improves error **53.8%**, but wider physical support and rank did not resolve chemistry. The target patch envelopes capture 92.5% of the *top-38k target mass*, vs 44.5% random. That is a generous **coverage proxy**, not actual atom-level coverage or E2. Tilting the target chart increases exact grouped support entries from 16,565 to 75,459 without improving the matched fit, and the residual-coordinate variant lowers fit error despite a lower numerical rank and a higher support floor. Already continuous fits fail; the main limitation is not six-bit rounding.

The [bounded compiler](../../round22/dispatch/README.md) independently recompiles the target-coordinate lookup at **1,123 J8 T/pass/Q128**, down from 1,187; all 81,920 dirty/pad/XOR/undo checks pass. Conditional λ=52 resource score is **106,747,056**, with scored Q381. The independently rebuilt residual-coordinate chart verifies at **1,144 J8 T/pass/Q128** (raw 1,192), scenario **107,579,160** and another 81,920 passing checks. These are cheaper than the latest R22 compact best, but neither is a competing chemistry solution. The exact support floors rule out a pass after coefficient-only refinement. No full chemistry or score promotion is claimed.

## Whole-group transfer check

Test all 400 single whole-group transplants for each of three leading fresh designs into the exact R22 1.5272 Ha incumbent. For each proposal fix every other group and do the exact positive rank-15 projection in the new group span, then compare to the **same matched exact PSD update in the old group's span**. No improvement in any of 1,200 tests. Even the best residual-full-tilt transplant loses 0.025608 Ha² of local projected gain. These coordinates can supply new proposals, but swapping full patches into the good compact candidate is not justified by this screen. It does not rule out combinations/hybrid subsets.

## Reproduce

Use the unchanged fixed FeMoCo source and environment from Round 16. Add Round 18 lowrank, Round 21 controls, and the usual scoring/compiler directories to PYTHONPATH. Use the [R22 overbook continuation](../../round22/repriced/README.md) forward diagnostic exactly as supplied in receipts; only its first 76 one-body angle words are carried into the new atlases. It also supplies the target residual for patch selection. All source and archive digests are recorded. With single-thread numerical libraries:

    python -m unittest -v test_bridge_charts
    python bridge_charts.py S14.npz R22-overbook-forward.npz atlas --designs coordinate tilted random residual
    python bridge_charts.py S14.npz R22-overbook-forward.npz tilt --designs rot4 rot6
    python bridge_charts.py S14.npz R22-overbook-forward.npz residual-set --designs residual-coordinate residual-rot4
    python transplant.py S14.npz R22-overbook-forward.npz transfer atlas/coordinate.npz atlas/tilted.npz atlas/residual.npz
    python bounded_mixed.py atlas/coordinate.npz coordinate-exact --order 3 --check
    python bounded_mixed.py residual-set/residual-coordinate.npz residual-exact --order 3 --check

Receipts and checks are text-only; generated angle lookups and orbital arrays can be regenerated with these commands.
