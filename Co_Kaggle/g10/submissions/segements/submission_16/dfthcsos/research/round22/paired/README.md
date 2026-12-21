# Verified composition: price-aware orbitals plus exact rebased lookup

Recompile the completed-price candidate **after** its independently paired five-sweep continuation, not a similarly named one-pass archive. Its molecular word-kernel E2 is **1.5521063729880653 Ha** versus **1.5813532610159227 Ha** on equal extra frozen sweeps, a **1.85%** reduction. Same words and coefficients during dispatch changes; this compilation-only step changes no angle or chemistry. The exact emitted J8 lookups have **1,158 T/pass**, down from **1,239 T/pass** at the same peak ANGLE Q128 and scored Q381. All 81,920 independent dirty XOR/undo checks passed. The λeff=52 projection is 108,133,896, not an actual normalized score.

The input SHA-256 is `985a036ebfd5eef35d51ed2b1e7c1adbd85a7a851a35260df5cadf5c6fe58520`; see the [molecular recipe](../diverse/README.md) to regenerate it. Then run the unchanged [bounded compiler](../dispatch/bounded_mixed.py):

    python bounded_mixed.py paired-new/diagnostic.npz paired-basis --order 3 --check

The chemistry still fails 0.020 Ha. This is not a full official replay.
