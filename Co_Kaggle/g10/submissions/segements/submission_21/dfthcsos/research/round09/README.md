# Submission 21 FeMoCo research handoff

The best candidate with both official and independent correctness evidence
is **13.063731919×** vs Submission 14 (cost **256,863,782.05**). The
**15×** goal was not reached: it requires cost at most **223,706,639.22**,
a **12.91%** reduction from the best verified candidate. This is a local
competition-verifier result, not a Kaggle submission.

## Rebuild and verify the best result

Use the [Round 04 reproduction commands](../round04/README.md#reproduce).
The unchanged verifier passed all **78,016** shots and the independent
test passed **54,855 address/word checks per circuit** over all 15
circuits. The largest lookup has **128** qubits. The candidate digest is
`b7897d384f281bda0ce7b5159d857782a8e33fb4a96a897fc7bd1f70f5b7c27f`.
The [official receipt](../round04/receipts/high-cache-official.json),
[independent receipt](../round04/receipts/high-cache-independent-xor.json)
and source are archived. Regenerate artifacts from the unchanged supplied
inputs; no binary has been copied into this research branch.

The linked Submission 21 scored **13.746×** when run through the official
scorer; 14 of its 15 lookups failed the independent arbitrary-incoming-word XOR
test. That is why the exact benchmark used for promotion here is different.

## What was ruled out

- **Fixed chemistry:** [batch width](../round05/README.md),
  [decision DAG, address cuts and output-basis changes](../round06/LOOKUP_ARCHITECTURES.md),
  and the final [adjacent-address and window difference test](WINDOW_SCREEN.md)
  did not cut the verified 3,556 lookup Toffolis per pass. The last tested
  window design needed 5,504 products even before high-side costs and
  width constraints; the nested variant needed 5,892 under its own
  optimistic accounting. The fixed-chemistry target permits 2,682.
- **Compact chemistry:** the [real dictionary](../round06/README.md) crossed
  the 20 mHa screen only with unrestricted mixing across groups. Neither
  tested grouping, ordinary seven-bit rounding, [direct signed
  within-group fitting](../round07/README.md), nor [group-first PSD
  initialization](../round08/README.md) produced admissible chemistry.
  The compact resource audit also shows that increasing angle precision
  from seven to eight bits sharply reduces the lookup budget for the
  tested shape and batch size.

These results reject the tested variants, not every route to 15×.
A fresh round needs a different, testable design: for example, train the
grouped, positive-semidefinite model on the seven-bit representation
from the start, or propose a shared-product lookup architecture with an
explicit width and cost estimate below the established budgets.
Neither should be represented as a demonstrated path.
