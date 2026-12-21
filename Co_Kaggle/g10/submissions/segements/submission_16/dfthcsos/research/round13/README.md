# Round 13: spending compact budget on a real sixth bit

**New full official result: 1.838884× against S14**; all 254,464
default shots passed. The cost is 0.1335% below Round 12 and remains
16.314× above the 30× ceiling. [Official receipt](full/thirteenth-official.json).

The fixed FeMoCo data, shifts and official verifier are unchanged.
All compact results are exact-word chemistry and exact circuit-resource
diagnostics, not full scores. The 0.020 Ha E2 gate remains unmet there.

- [Sixth-bit chemistry](sixbit/SIXTH_BIT_UNLOCK.md): sparse, molecularly ranked
  sixth-bit edits on C=12 reach **2.955412 Ha**, versus **3.095697 Ha**
  for matched frozen-word weight fitting (−4.53%). All five original
  word bits and the one-body word table are fixed. The resulting
  184 extra bits use the exact compact lookup budget guard.
- [Completion-first sixth-bit fit](sixbit/SIXTH_BIT_UNLOCK.md):
  **2.936466 Ha / 1,087 T/pass** at J8/Q128, vs matched frozen LSB
  **3.096464 Ha / 1,065 T/pass** (−5.17% E2); both passed 81,920
  exact lookup checks. Wider sparse proposals than the main run
  confound the effect of operation order.
- [Actual b6 fit plus inactive completion](composition/README.md):
  unchanged **2.955412 Ha**, with J8 **1,185→1,090 T/pass**, all 81,920
  simulated dirty-word/padding/undo checks passed. This increases the
  estimated remaining λ=52 budget from 52 to **147 T/pass**.
- [Chemistry-preserving b6 encoding](encoding/README.md): properly
  retargeting inactive branches to J8 drops the zero-LSB embedding
  from **1,165 to 1,065 T/pass** at peak ANGLE Q128 and E2
  **3.114344 Ha** unchanged. Inherited b5-oriented J9 completion did
  not improve the J8 b6 bill.
- [C11/C12 rank control](rank/README.md): at the same fixed compact
  geometry, C=11 shows only **0.004916 mHa** added error after matched
  refits. It buys 33 more forward T/pass on the unchanged J8 b6
  embedding at assumed λ=52, at the cost of a stricter rank ceiling
  (297 versus 324).
- [Support-aware compact b5 reseeding](support/README.md): fixed C=12
  comparison: mildly support-biased proposals cut transient gate cost,
  but after giving the stock method the same completion, the best
  matched same-cost chemistry gain over stock was only 0.075%.
- [Separate full-score track](full/THIRTEENTH_PLANE.md): coupled chemistry
  margin repair before a thirteenth high-only plane. Repair enabled
  nine word passes across 25 trials versus zero across 24 unique
  unrepaired trials. The selected candidate passed the full verifier.

Next compact control: run **matched C11 and C12** sixth-bit chemistry
on the same inactive-completed b6 table, with identical row proposals,
acceptance and emitted budget. Compare exact E2 and a signed relaxed
span floor to distinguish capacity loss from local optimization. Any
extra low-bit headroom is a resource result until the chemistry gate
is satisfied. Keep correcting inactive branches after real chemistry
changes, because reachability must be recalculated on the new chart.
