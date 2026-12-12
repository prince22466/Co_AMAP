# Fixed n915 aligned-component contrast

Registration dacfc04f75826bf4a281cd6bf0c119a897bac3ac. Read only owned
n915 source and the pinned strip915 experiment from PR #290 eb1d6e1.
Reuse its source selection, unchanged export guard and hardlp verbatim.
Freeze offset g by replacing y with the mean y of the connected component
formed by all internal near contacts (gap ≤1e−7) with folded relative
angle <1e−6° in absolute value. Center and population-standardize the
34 assigned values. Verify 49/71 aligned, sizes 14,7,7,1×6, sd≈2.17303770,
and internal mean-over-signs H total change .000455185 vs .007311260 smooth
at .001 rad RMS. The aligned contacts are not hard constraints in the LP.

* Initial raw + unchanged guard ×(1+1e−9) verification; compare to literal
  source even though its default-parser stress test rejected. Stop on any
  failed prerequisite, cap or invalid new export. No rerun.
* Only ±.001g, all centers individually ±.18 including dilation, working
  trust .18−3e−8; other bearings fixed. Same native maximum-gap plane at
  the new angles, reselect once, one common minimum-side LP on each set.
  3,560 source pairs at radius ≤1.93 (√2(1+2·.18)<1.93), all walls.
  HiGHS-IPM presolve 1e−9 feasibility, ≤2 s/LP, ≤4 attempts,
  ≤45 process CPU s single thread including control and endpoint checks.
* All 418,155 physical pairs and walls, center and angle trust and three
  pinned v20 routes required on saved bytes. Report any strict decrease
  in worst side over literal, not a reduction against raw default rejection.
  Practical/method threshold ≥1e−5 below literal and best controls, and
  ≥1e−6 old through-plane failure in each axis with physical separation.
  Compare sign by sign against saved .001 smooth and constant; include
  unchanged and zero. No additional arms, lifts or upload.
