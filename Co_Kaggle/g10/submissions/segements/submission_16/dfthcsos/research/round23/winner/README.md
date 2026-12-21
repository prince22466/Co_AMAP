# Independent mixed layout on the chemistry winner

Archive SHA-256 `15358f8664caf71c13f1851b7b8aa008573ec9a80ba66a1ea742399f0fc35f8f`. The [continued witness-selected cohort](../cuts/README.md) is the same exact array and chemistry, **1.4944799278917362 Ha**. Independently emit the iterative J8 low-5 and low-6 families and then select the cheapest per batch at the same layout contract. The mixed result is **1,226 T/pass**, peak ANGLE Q128, and scored Q381. This is down from 1,354 stock and 1,234 under the successful single-cache-layout iterative compiler; the hypothetical λ=52 score is 110,828,328. All 81,920 independent dirty XOR and undo checks pass. No full chemistry/score pass.

    python iterated_basis.py continued-witness/diagnostic.npz winner-l5 --j 8 --low 5 --order 3 --check
    python iterated_basis.py continued-witness/diagnostic.npz winner-l6 --j 8 --low 6 --order 3 --check
    python mix_layouts.py continued-witness/diagnostic.npz winner-mix winner-l6 winner-l5

Set PYTHONPATH as in [the fixed-seed layout tests](../layout/README.md).
