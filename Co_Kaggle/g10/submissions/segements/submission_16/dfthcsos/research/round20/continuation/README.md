# Independent continuation and exact completion composition

After the matched five-sweep cold starts from [core response assignment](../coupling/README.md), give both the frozen and core24 geometries five additional forward PSD sweeps with no physical word changes. The unchanged molecular word kernel, queried independently of the optimizer, gives:

| Geometry | E2 after 10 total sweeps (Ha) | Assembled rank |
|---|---:|---:|
| Frozen | 2.257608184 | 300 |
| Core24 cross-library | **1.725327650** | 262 |

This is 23.6% better than the matched frozen geometry and 17.3% below Round 19's best compact diagnostic (2.085490699 Ha). Next combine the independently continued coefficients with the already emitted and dirty-checked completed words. The quadratic rows agree to 1.17e-16; the unchanged kernel reports exactly the same E2 at displayed precision. Completed J8 is **1,142 T/pass**, peak ANGLE Q=128, and scored Q=381; λ=52 remains only a scenario. The completion circuit checks apply because the words, dispatch and shape have not changed. The new combined artifact is not a full submission. The group-aware floor for this geometry and the rank of the fitted result both rule out calling it a near pass; the 30× target requires a materially new geometry.

Reproduce with the [Round 18 exact_refit.py](../../round18/tails/exact_refit.py) for five sweeps each on the raw core24 and zero-start frozen geometries from the coupling recipe. Then run:

    python combine.py S14.npz continued-core24.npz completed-core24-j8.npz combined.json

Use the S14 pinned source and the same R13 exact six-bit bill imports. Input and output digests appear in the JSON receipts.
