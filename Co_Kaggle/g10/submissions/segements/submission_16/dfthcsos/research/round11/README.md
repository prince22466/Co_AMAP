# Round 11: better compact orbital selection and an eleventh-plane candidate

The fixed FeMoCo data, shifts, and official verifier are unchanged.
The compact 30× route is still a chemistry problem, not a passed
**New full official result: 1.834417× against S14** (cost 1,829,245,306.90;
254,464 shots). It is 0.116% lower cost than the previous verified result
and still about 16.35× over the 30× limit. See the [official receipt](verified/eleventh-official.json).

submission. All the compact tests below miss the 0.020 Ha E2 gate.

| Workstream | Measured result |
|---|---|
| [Spectral-marginal orbital selection](orbital/README.md) | Three matched six-mode sweeps: **3.394633 Ha** versus **3.897045 Ha** for stock diverse ranking, 12.89% lower E2 with the same screened-row count and emitted 1,245 T/pass. A wider 13-mode variant reached **3.330674 Ha** versus **3.910838 Ha** at the same width, row budget and cost (−14.83%); 90,112 simulated dirty-word/padding applications passed. |
| [Exact compiler composition](composition/README.md) | The actual six-mode 3.394633 Ha table emitted under J9 at **1,105 T/pass**, peak ANGLE Q125, and passed all 73,728 dirty-word/undo applications. Assumed λ=52 cost proxy 105.317M, not a full score. |
| [Quarter-turn polish](polish/LOCAL_BRANCH_COMPOSITION.md) | Finite screening reached **3.757473 Ha** versus **3.935032** for linear screening and **3.996117** for weights-only at the same 1,245 T/pass. These start from R10, not the new orbital winner. |
| [Whole-group portfolio](crossover/README.md) | Four same-label ancestor dictionaries produced zero accepted exchanges in 81 updates; exact E2 and T matched weight-only. |
| [Walsh address parity](chart/WALSH_WINDOW_UNLOCK.md) | Signed window-local address parity changed 96 rows and gave **3.937578 Ha / 1,130 T** versus weight-only **3.995479 Ha / 1,128 T**. Global parity matched the control. |
| [Eleventh high-only plane](verified/EXTRA_PLANES.md) | New verified 1.834417×, 0.116% lower cost than Round 6; all 254,464 official shots passed. Not a compact 30× candidate. |

The most promising compact follow-up is to combine the new
spectral-marginal geometry with finite quarter-turn polish **on the
same checkpoint**, then re-emit the best actual table. On the fixed
compact geometry, an apparent resource pass is not a chemistry pass.
