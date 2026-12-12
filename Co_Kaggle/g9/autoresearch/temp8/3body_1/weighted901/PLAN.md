# n901 / weighted recourse, pre-run freeze

Pre-registration: main 53ed09cc36f1ccc265a547da7cf7ea8dbe0b801e. Use
the stricter 2 s per LP. Only S13 n901, 30.50220 width, no lift in this
pilot. No other layouts or scores as geometric inputs.

* One process, single solver and BLAS thread, 150 CPU seconds including
  prerequisites, no fresh caps. LP 2 s each, master 0.6 s/512 nodes.
  ≤109 LP + ≤40 MILP. Numerical failures are not exclusions.
* Controls A/B in model.py trap one changed direction / two independent
  pressures. Native signed alternatives only, zero yaw, all pairs, D=1.3;
  W=2.01/3.01 and budgets 1/2 changed pairs. Per fixture one necessary LP
  then at most 8 assignments and two survivors per arm. Check that the
  proposed chain swaps also separate all actual tiles at the analytical
  witnesses; in B neither single release beats W=4. Test the yaw remainder
  at an actual switching corner. Require both controls before n901.
* Exact rational input recentered on midrange of centers per coordinate.
  Keep all pairs at most 1.768 apart; each omitted pair stays disjoint at
  D=.125. All walls stay. All |yaw|≤.004. First diagnostics are the same
  zero-remainder tangent rows with/without step bounds at fixed width.
  The unrestricted diagnostic is not a permission or a geometric bound.
* Signed rational normals denominator 1e10. Most separated of the 8
  signed native axes at the source, then best other native and best
  ±.004 pivot about old, treating distances <.0005 as duplicates. Tie by
  generation order. Discard alternatives certified unreachable by one
  necessary row over the full trust box. Only this library is at issue.
  No recentering or trust changes between arms.
* Each selected signed plane is enforced by all its retained pairs of
  active affine corner tangents. Necessary uses +R per support in the
  RHS, sufficient uses −R, R=5.665e−6. Uniform slack σ added to every
  RHS, minimized even below zero. Only positive integer-weighted exact
  box residual D* can cut; use old and replacement rows, never demand a
  wall change. A different direction can pay a finite, outward-rounded
  capacity. One common necessary root, stop if no cut or alternatives.
* Treatment: at most 12 changed pairs, one choice per pair. Minimize
  changes then nominal deficit over all accumulated weighted inequalities.
  Control: rank by positive multiplier sum of the common root (including
  zero fallback), tie by cheaper deficit then pair. For q=1..12 select top
  q, once all preferred-native, once all preferred-pivot, falling back
  if unavailable; skip repeated assignments. Both ≤24 distinct trials,
  same per-assignment budget. Interleave both arms. Never recycle caps.
* First two relaxation survivors per arm receive at most one sufficient
  and one nonlinear-support fixed-angle center LP apiece. Pick the yaw
  vector with lower maximum true deficit at its own solution. Old miss
  ≥1e−5 on changed pairs and positive chosen/wall clearance ≥2e−8 required.
  Stop at the first successful hard offer per arm, unproved numerical
  status/cap, two survivors or exhausted menu/opportunities. No pressure
  polishes. Check all pairs, walls, actual chosen planes and saved bytes
  by raw decimal, pandas round-trip and default v20 before any offer.
  Excluding a tested survivor to avoid repetition is NOT infeasibility.
