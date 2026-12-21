# Round 10: replace the orbital span, then rebalance the exact lookup

**Verified best remains 1.832288× vs S14. The 30× requirement is unmet.**
The fixed FeMoCo data, shifts, and official verifier are unchanged.
All low-cost results in this round are compact chemistry diagnostics;
none meets the 0.020 Ha E2 gate or claims an official full score.

- [Orbital geometry](geometry/ADDRESS_CONDITIONED_RESEED.md): after two
  matched sweeps the residual-span-aware proposal reached **4.425920 Ha**
  versus **5.967757 Ha** for both independent ranking and weight refits,
  at identical emitted 1,245 T/pass. Four more sweeps reached
  **4.012135 Ha** versus **4.292389 Ha** for continuation with weights
  only. The relaxed frozen-span floor fell to **1.561139 Ha**, down
  from **2.885061 Ha** on input.
- [Append-only bound](span/README.md): holding the R9 dictionary fixed
  requires at least **261 new independent pair directions** even with
  arbitrary extra vectors and signed weights. This rules out a small
  append-only repair to that dictionary, not other compact fits.
- [Exact lookup rebase](arch/LOOKUP_REBASE.md) and
  [geometry-plus-compiler replay](composition/README.md): regrouping
  mixed-address dependencies lowered the emitted lookup to **1,106
  T/pass** at ANGLE Q125 without changing either chemistry result, including **4.012135 Ha** after continuation.
  The scenario cost proxy is **105.356M** at assumed λ=52, not a score.
- [Molecularly ranked exceptions](interval/MOLECULAR_INTERVALS.md):
  matching 96 exact trials plus PSD refits, chemistry-ranked intervals
  obtained **5.617077 Ha / 1,267 T**, versus Hamming ranking
  **5.797679 Ha / 1,315 T**. Isolated chemistry-ranked changes did
  better at **5.494661 Ha / 1,268 T**; interval coherence was not needed.
- [Joint label and orbital branch fit](labels/JOINT_WINDOWS.md):
  separate checkpoint: joint labels and branch switching reached 5.621097 Ha at 1,245 T versus 5.986219 Ha at 1,243 T for labels alone. This is a matched pair on changing shared labels versus switching
  branches that keep the same low-three-bit structure.

The molecular evidence favors reallocating existing pair directions
using the current residual, while treating the exact compact lookup as
a hard resource constraint. More fixed-word fitting, a small append
stage, or additional Hamming-ranked changes do not address the dominant
error. Plot a new matched trajectory under the same geometry-vs-weight
controls before generalizing these gains.
