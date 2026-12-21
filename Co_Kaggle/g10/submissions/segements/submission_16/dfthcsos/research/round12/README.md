# Round 12: twelfth verified plane, and compact rank headroom

**New full official result: 1.836430× against S14** (cost
1,827,240,911.12; all 254,464 default shots passed). That is 0.1096%
lower cost than Round 11 and 16.336× above the 30× ceiling. The
fixed FeMoCo data, shifts and official verifier are unchanged.

- [Full twelfth-plane verifier and exact checks](full/TWELFTH_PLANE.md):
  T54,308, scored Q681, ANGLE peak Q126 and E2 19.991784 mHa.
  Only 0.008216 mHa of E2 margin remains; do not treat this trajectory
  as a margin-robust optimizer.
- [Matched compact composition](compose/FINITE_AFTER_MARGINAL.md):
  finite angle polishing on the stronger R11 seed lowered E2 to
  3.114344 Ha vs 3.289637 Ha with matched weights (−5.33%) at identical
  1,245 forward T/pass. The best ordered variant reached 3.113364 Ha
  (only another 0.031%). The pure finite archive separately
  [passed exact J9 replay](replay/README.md) at 1,105 T/pass.
- [Fixed-geometry factor-rank frontier](rank/README.md): C=12 and C=16
  match within 0.000001 Ha on both the R11 seed and new finite table.
  C=12 gives an assumed λ=52 J9 proxy of 99.872M, freeing 138 more
  forward T/pass than C=16. With identical decoded words, a six-bit
  C=12 embedding leaves 72 T/pass of J8 headroom; training that bit
  is still untested.
- [Matched paired-group replacement](span/README.md): paired joint
  search lost to sequential proposals at equal row count. The best
  peer-conditioned paired run reached 3.253037 versus sequential 3.223621
  Ha. All emitted the same 1,245 T/pass.
- [Exact mixed-signature resource frontier](frontier/README.md):
  exhaustive fixed-word basis search tied the old 1,105 T/pass.
  Changing only inactive angles then cut to **1,005 T/pass** on R11
  words and **1,007 T/pass** on the exact R12 finite-polished table,
  without changing its 3.114344 Ha E2 or Q125. Both passed exact lookup checks.

The compact candidates still miss the 0.020 Ha E2 gate by over
150×. Their exact circuit counts and score proxies are not full scores.
The next high-leverage compact tests are joint chemistry and resource
updates using C=12: spend some freed budget on structured sixth-bit
changes and compare against a fixed geometry b5 baseline. Keep the
accepted word structure and exact resource budget checked independently.
