# The folded trajectory is long enough; its self-crossings are not sparse enough

**No n66 offer.** At W=8.550 the largest legal subset among *all 203 registered origins* was exactly **45 squares** with reflected bearings and **46** with the same centers at fixed bearing. Both maxima have a literal witness and a matching upper bound across registers. This is not a continuous-origin, all-slopes or unrestricted-packing bound. The one-short physical gate of 65 failed before full-count search.

## Experiment

Shrink the center box by the common wall support h=7/(2√37) for bearings ±atan(1/6); its side is b=W−2h. Folding a rational (6,1) ray through that inset square makes a closed trajectory of length 2b√37 = 90.015239268… . Mark 90 equal-time labels, giving straight-flight pitch 1.000169325…; no two successive same-leg orbit-oriented squares need compress. Twelve vertical and two horizontal wall reflections occur over a cycle. These facts **do not** imply enough material: all conflicts, not just adjacent time labels at turns, cost retained sites.

The x-intercept at zero y phase is u=(i+1/4)/29 for i=0,…,28. Let t=k/90+(j+1/8)/(7×90), j=0,…,6, k=0,…,89. The unfolded periodic coordinates are (u+6t,t); applying the triangular fold to each coordinate puts each center in the inset box. The quarter/eighth phase offsets avoid undefined tangents at reflections. The treatment assigns each tile the local reflected ±θ tangent. The comparator fixes +θ on the **identical sites**. No coordinates came from an existing layout.

## Why these are actual finite optima

* For each register, form the true unit-square conflict graph from all 4,005 pairs. Every matching of m disjoint overlap edges forces ≥m deletions. The registered graph matchings range from 43 to 45 edges in both arms. Every register already fails the 24-deletion budget for retaining 66. In the orbit arm, **31–43** edges in each stored matching connect *nonconsecutive cyclic labels*, more than the entire budget even after discarding all immediate-neighbor conflicts. The corresponding range in the matched arm is 27–43.
* A partition of all 90 labels into disjoint conflict cliques gives a second upper bound: at most one label per clique. Across all registers these caps plus the matchings give global uppers 45 and 46. Exact independent subsets attain them. Individual register optima need not have been determined.
* Local mechanism control: at register (0,0), same-negative-leg labels 8 and 9 are truly separated when their squares reflect with that leg but overlap with a fixed +θ bearing; same-positive-leg labels 0 and 1 are separated in both arms. The legal 8/9 pair is separately serialized and verified. Improving this local pair did not improve global capacity.

**Exact geometry.** Folded unit fractions of span b have rational components with common denominator D. Multiply physical center differences by √37; the common multiplier on the fractional differences is α=W√37−7. For either tile normal (6,s) or (−s,6), s=±1, the total corresponding support is 37 in these scaled/unnormalized coordinates for like bearings, or 42 for unlike. If d is the greatest absolute integer center difference projected on the four candidate integer normals, separation is αd>tD for t=37 or 42. The generator checks the sign of 37(171d)²−[20(tD+7d)]² exactly. No equality occurred. The independent replayer calculates center fractions afresh, derives each support from its dot products rather than a 37/42 case table, encloses √37 by rational integer-square-root bounds, and rechecks every pair sign and every stored matching, clique and witness.

## Own-count comparison and work

The 45-square reflected witness measured **8.22701873818**, the 46-square fixed witness **8.38557317580**; S13's own-count grid fallback for both is **7**. The mechanism fixture and both full independent subsets pass the raw, pandas round-trip, and pandas-default v20 routes. Independent 55-decimal interval checks cover every pair on each parse; smallest certified separation in the saved true layouts exceeds .0001693252. No n66 coordinates were needed or read.

Each arm was capped at 100 CPU seconds and 50,000 optional decision-search nodes with one thread. All 203 registers were completed in about .62/.58 CPU seconds in the generator. No decision-search node was needed. No second slope, origin tuning, free refit, full portfolio or Kaggle action.

## Replay

From this directory, supplying the S13 source and pinned evaluator directory:

    sh check.sh ../../../s13.csv ../../../local_replay
    sh check.sh ../../../s13.csv ../../../local_replay rebuild

The default independently audits 813,015 pair signs per arm and both certificate collections; optional rebuild also reconstructs their byte streams. Only final own-count S13 scalar checks use the source CSV; no target poses. Audit SHA-256: 6c56b3fa4edbba5ea3164e7982b2de40786c9fc9c8929706cce7638277ebf429.
