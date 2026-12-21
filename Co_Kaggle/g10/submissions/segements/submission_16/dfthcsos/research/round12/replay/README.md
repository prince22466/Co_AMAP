# Exact J9 rebasing of the finite-polished compact table

Direct composition on the R12 finite-polished 13-mode table, without
changing its words. The unchanged official word evaluator reports
**E2 3.1143441454 Ha**. Exact stock J9 emits **1,127 T/pass**;
quotient-rebased J9 emits **1,105 T/pass**, both at peak ANGLE Q125.
The latter passed **73,728 dirty-word/undo/padding applications**.
Its assumed λ=52 cost proxy is **105.316848M**, not a full score.
The word error is still over 150× the 0.020 Ha E2 gate.

Reproduce the finite archive using the [composition recipe](../compose/FINITE_AFTER_MARGINAL.md).
Add the [Round 10 arch](../../round10/arch/LOOKUP_REBASE.md) script directory
to its Python path and run:
```bash
python "$P/research/round12/replay/fixed_j9.py" "$FINITE" "$OUT/j9-finite"
```
[Exact receipt](finite-receipt.json) · [Lookup replay](finite-check.log).
