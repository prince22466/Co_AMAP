# n915: one preselected connected-strip signed-gradient comparison

Static inspection authorized 4d77978ed4987b3b01a926d266c2f583194790ad;
trial approved 43fd3dbabead1ddd8df7e12e1bb643138e556e19. No other n.

* IDs in the component of 18 in |folded-bearing difference| ≤0.25°,
  both folded angles in [−21.8,−20.6]°, and SAT gap ≤1e−7. Expect 34.
* All (x,y) free within ±.18 per coordinate of the centered S13 source.
  Leave 3e−8 numerical room for center dilation. All wall constraints
  enforced. 881 remaining angles immutable. For the selected 34,
  g=(y−mean_y)/population_sd_y. Use offsets α times g vs α times 1,
  α=±.001 and ±.009 radians, RMS matched, |offset|≤.016. Plus zero.
* Verify literal n915 and only apply the already specified 1+1e−9
  center dilation for export, including the untouched guard control.
  Stop entirely if that control fails any parser or hard geometry.
* Each case receives two hard width-minimizing all-center LPs, first on
  most open of 4 native separating axes at the new angles and old
  centers, then reselect at first solution. Source distances ≤1.93,
  since √2(1+2·.18)<1.93. One thread HiGHS-IPM, presolve, 1e−9
  feasibility, ≤2 seconds/LP, ≤18 calls, 90 process CPU seconds total.
  No retries. Timeouts are inconclusive. Record both solved sides, hard
  diagnostics and LP multipliers. Only second solutions are final exports.
* Post-check actual wall containment, every physical pair, angle and
  center budgets, and all 3 parser routes on final bytes. A practical win
  requires worst side ≥1e−5 below the literal source width; record any
  smaller strict delta separately. Gradient credit also requires ≥1e−5
  vs best valid constant and zero, plus distinct source through-path
  links incident to the strip (x- and y-dominant normals respectively)
  whose old signed planes miss by ≥1e−6 and which are actually separated
  after the move. No causal claim on an incomplete matched comparison.
* Static incidence diagnostics are not proof of positive force:
  take max-gap normals at gap ≤1e−7, peel vertices whose incident forces
  fit an open semicircle with angular margin >1e−8; retain x/y paths
  using signed components >1e−6 in magnitude. Report separately the
  post-solve numerical dual loads and actual contacts.
