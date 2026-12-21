# Round 9: early gains under longer training, and budgeted repairs

**Verified best remains 1.832288× vs S14. The 30× requirement is unmet.**
The fixed FeMoCo data, shifts, and official verifier are unchanged.
The compact tests here are exact-word chemistry and exact emitted lookup
counts, not official full submission scores. None meets the 20 mHa E2 gate.

| Workstream | Result |
|---|---|
| [Matched continuation](mixed/MIXED_CONTINUATION.md) | The static sensitivity mask's early chemistry advantage reversed. Eight exact native sweeps: 1.815682 Ha control versus 1.976258 Ha mixed (+8.84%); lookup stayed 3,058→2,968 T/pass. |
| [Factorial](factorial/README.md) | Both constraints together reduced lookup to 2,887 T/pass (−5.59%) but increased E2 to 2.214896 Ha versus 2.019403 Ha control. Exact dirty-word replay passed. |
| [Lookup exceptions](lookup/WINDOW_EXCEPTIONS.md) | At the same exact b5 budget of 1,348 T/pass, coherent interval repairs improved E2 to 17.261039 Ha versus 17.980539 Ha for single-window repairs. At b6 the coherent variant repaired more bits but gave slightly worse chemistry. |
| [Early shared template fits](template/EARLY_XOR_TEMPLATES.md) | At 1,245 T/pass and peak ANGLE Q115, jointly refitting window labels cut E2 from 6.896750 to 6.117421 Ha versus matched weight-only refits (−11.30%). The pre-update frozen-span floor was still 3.490858 Ha. Both miss 0.020 Ha by orders of magnitude. |
| [Molecular curvature and verifier audit](geometry/MOLECULAR_SCREEN.md) | The signed molecular snap proxy beat the amplitude-only clipping proxy by less than 1.11 mHa on fixed dictionaries; no score claim. The previous best's manifest, official words, resources, and recorded shot arithmetic were independently audited without a new shot replay. |

The most promising change in direction is **learn which exceptions to spend
the lookup budget on using molecular residual gain**, not bit Hamming
distance. Consider a block-coordinate optimizer that learns shared windows
and their correction intervals jointly with compact orbital groups:
use emitted resource tests as hard constraints, the curvature screen to
shortlist proposals, and exact molecular E2 for acceptance. Keep the
baseline unstructured trajectory as a matched control. Static coarse masks
and freezing templates derived from unrelated post-fit bits did not produce
a converged win in these runs.
