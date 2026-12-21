# Iterated exact output rebase and mixed cache layouts

Freeze the repriced Round 22 word archive, SHA-256 `51495873914f909e96d6e592d698b4052d1035589417c2247e225dd033f92a09`; unchanged word-kernel E2 is **1.527195517 Ha**. The earlier order-3 rebasing method measured 1,204 J8 T/pass. Applying the same order-3 offers again *in the newly chosen basis* can reach combinations not available in a single pass in the original basis. Keep only strict fee improvements; compose all CX basis changes in order and invert them exactly around the XOR lookup. Also test a single order-4 pass for comparison.

| Fixed archive layout | Peak ANGLE Q | T/pass | λeff=52 scenario |
|---|---:|---:|---:|
| J8 low 6, iterated order 3 |128|1197|109,679,232|
| J8 low 6, one order-4 pass |128|1193|109,520,736|
| J8 low 5, iterated order 3 |112|1284|113,126,520|
| J8 low 4, iterated order 3 |128|1464|120,258,840|
| J9 low 5, iterated order 3 |118|1607|127,908,144|
| **J8 select cheapest tested batch circuit** |**128**|**1180**|**109,005,624**|

Lower ANGLE Q does not automatically lower scored Q; for both J8 low5 and low6, scored Q is 381 on this shape. The J8 hybrid uses only circuits emitted for the *same* exact word archive, width and batch index. Its serialized family was reread with the unchanged organizer loader, actual gate statistics and layout checked, and **81,920 dirty/pad/XOR/undo checks passed**. It saves 24 T/pass versus Round 22 at fixed words. No full chemistry/score pass.

Put the [Round 22 bounded compiler](../../round22/dispatch/bounded_mixed.py) on PYTHONPATH with the earlier scorer and compiler dependencies, then run:

    python iterated_basis.py seed.npz exact --j 8 --low 6 --order 3 --check
    python iterated_basis.py seed.npz exact-j8-l5 --j 8 --low 5 --order 3 --check
    python iterated_basis.py seed.npz exact-j8-l4 --j 8 --low 4 --order 3 --check
    python iterated_basis.py seed.npz exact-j9-l5 --j 9 --low 5 --order 3 --check
    FEMOCO_BASIS_PASSES=1 python iterated_basis.py seed.npz exact-order4 --j 8 --low 6 --order 4 --check
    python mix_layouts.py seed.npz final-mix exact exact-j8-l5 exact-j8-l4 exact-order4

The family mixer asserts exact array identity, actual measured per-batch gates and the common word layout. The receipts distinguish scenario projections and physical peak workspace.
