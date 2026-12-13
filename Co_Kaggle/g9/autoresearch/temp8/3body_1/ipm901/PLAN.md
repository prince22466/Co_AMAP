# n901 exact presolve + IPM, separately registered follow-up

Main 196b5241d1b76e0f1676dbd034d1f68c87f33382. Keep the scope of
../weighted901/PLAN.md, source and menu unchanged, including W=30.50220,
all nominal signed supports, mandatory walls, x,y ±.125, yaw ±.004 and
corner R=5.665e−6. No n962 generation or additional fit.

* One thread, 135 process CPU seconds including prechecks, no cap resets.
  HiGHS-IPM, presolve, tolerances 1e−9 and normal crossover, 2 s each LP;
  unchanged 0.6 s/512 nodes per MILP. At most 74 LP + 24 masters in this
  follow-up, including equivalence trials. A status failure, invalid
  expansion or timeout is not a proof; no retry.
* Two-upright toy at x=±.5,y=0, W=1.99, D=.125, yaw ±.004. Compare all
  four LP types full vs compressed; expect diagnostic σ=1/300 and
  necessary/sufficient σ=(.01∓4R)/3. Check all seven different necessary
  assignments of A/B against their archived full-model σ. Require
  agreement within 1e−8 and positive original-row residual on blocked
  cases. No production work on a toy miss.
* Recompute full blocks per assignment. Keep all unbounded diagnostic
  blocks. Else L=max over rows of their minimum deficit on the full
  variable box. Drop only whole blocks with every deficit ≤L on this
  box; retain the block attaining L. Remove an angular column only if
  zero minimizes every retained incident envelope simultaneously; test
  using slopes of all maximizing lines at zero. Every reduced row lifts
  by convex combination of equal RHS original rows, canceling eliminated
  columns exactly. No auxiliary epigraph or other reduction.
* Check each successful primal against all original rows, residual
  tolerance 1e−8. Lift reduced LP weights back to the full original
  row indices and verify the integer-weighted box support cut there;
  do not rely on dual accuracy. Exact endpoint LP remains uncompressed,
  with true fixed-angle supports and mandatory old-plane misses.
* First both original linear diagnostics, bounded then unbounded, same
  physical width/walls; these are not candidate motions. Shared necessary
  root next; stop if inconclusive. Up to 24 different assignments of
  ≤12 changed planes per arm, alternating. At most two relaxation
  survivors per arm through one sufficient LP and one exact LP each.
  No offer without true exhaustive SAT, all chosen projections/walls,
  old misses, trust and three v20 parser routes at the specified target.
