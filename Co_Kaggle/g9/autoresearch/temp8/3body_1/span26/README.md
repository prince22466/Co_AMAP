# 26 squares from first principles; no improvement at 5.610

The analytical seed matches the **5.621320343559646** S13 scalar to its reported precision before clearance. A small center guard gives **5.621320352802282** on all three pinned v20 routes. The separate 22-tile release witness fits at **5.60999990922**. Neither fitted arm puts all 26 in 5.610. There was no competition gain or submission.

### A control without incumbent geometry

Let W₀=3.5+3/√2. In [0,W₀]² place two three-level upright corner triangles (row lengths 3, 2, 1) at the bottom, two two-level triangles (2,1) at the top. Drop only the innermost bottom-left first-row unit, so five fit across the bottom and 17 remain in all four corners. Opposing vertical banks need at most five units of height. Put a 3×3 square of unit tiles at 45° with center (W₀/2,W₀/2+.5). Its L¹ radius is 3/√2. Measured from their respective box corners, the two lower bank tips extend to coordinate sum 4; the upper tips extend to 3. The lower distances to the diamond are exactly W₀+.5−3/√2=4, and upper W₀−.5−3/√2=3. Thus **17+9=26** fits. No S13 layouts or target graphs are read.

A smaller W=5.610−1e−7 works for a *partial* witness: lower the grain center by another W₀−W (relative to the recentered square), preserving both upper clearances. Remove only the two lower-bank teeth with local tips (1,3),(2,2) on each side. All remaining lower tips except (3,1) have sum ≤3. That last first-row tile clears the entire central grain because the grain's lowest absolute y is above 1. This opens both middle spans, but four real units are still missing. A factor 1+2e−9 applied to centers only protects all contacts in the two controls. The 22 is not used as a submission or as the search start.

### How the fit handles the neighboring shoulders

Start from the full analytical 26. All x,y positions range independently ±.24. Test fixed angles and independently variable ±12° offsets around the analytical angles. Both arms use a single **5.610** test box. No stochastic perturbation or post-hoc polishing.

For pair displacement (x,y), each signed face alternative of the two squares requires

    x cos θ + y sin θ ≥ ½ + (|cos Δ|+|sin Δ|)/2,

where Δ is the angle difference and θ is the chosen signed direction. Bound the right side below and both projected terms above over closed intervals. Remove a direction if it cannot clear the lower bound. For each survivor, subtract the upper contribution of y and infer the necessary interval of x; repeat with the axes exchanged. Take the **hull of possibilities**, not the intersection over alternative faces. Tighten both tiles using their difference bounds. Test the two halves of an angular interval for viability before eliminating a half. Wall conditions propagate analogously. This is necessary filtering; independent minima need not occur at the same angles.

Priority starts with the four end tiles on the grain's two middle spans and their four facing corner teeth. [The contractor](span.cpp) uses fixed point centers at 1e−7 resolution with bounds rounded outwards; angular split endpoints are π/960 multiples, with interior extrema included. A finite beam keeps at most 96 survivors by midpoint deficit per depth. Take up to one distinct decoded signature per 256 attempts. At midpoint angles, choose one still-possible direction per pair, then fit all centers together in the **original** ±.24 domain. These hard LPs can leave the subbox and exceed 5.610. They provide physical layouts, not infeasibility evidence. Exact registration and thresholds: [PLAN.md](PLAN.md).

| Budget and outcome | Fixed | Variable |
|---|---:|---:|
| Attempted boxes | 2,355 | 4,096 |
| Retired during pair-direction test | 1,072 | 23 |
| Retired by final direction scan | 15 | 0 |
| Survived local checks | 1,268 | 4,073 |
| Survivors not expanded due to ranking | 91 | 1,929 |
| Children generated but unchecked at cap | 0 | 193 |
| Legal LPs, distinct input labels | 10 | 16 |
| Best worst-route side | 5.621320430128186 | 5.634974584432664 |
| Gate passes | 0 | 0 |

The strongest variable endpoint actually turned one grain unit by 6° and changed 14 pair-contact classifications; it still cost about .01365 side compared with the analytical control. Much looser interval correlations kept 4,073 boxes alive, not evidence that any of them contains a short packing. **Neither arm proves impossibility**. In particular the 91 ranked omissions do not vanish just because the fixed-angle queue emptied.

### Verification and files

[Result](out/result.json) includes model status, labels, widths, hashes, route results, contact changes, counters and timings. [Audit](out/audit.json) replays 28 saved groups on literal decimal, round-trip pandas and default pandas. Independent 55-digit vertex projections check 325 pairs per 26 and 231 per 22, and the actual chosen signed planes and contact changes for every LP. A separate 60-digit interval trig check verifies the 1,920 stored-rule endpoint lower estimates (negative cosine uses the opposite endpoint). The audit checks saved box containment, signatures and child accounting. It does **not** certify the complete branch tree, each discarded box or solver optimality. No saved tree is claimed. Experiment and build together used about 2.3 CPU seconds on one thread. The compiled library is disposable.

Replay saved outputs only with the adjacent verification modules:

    sha256sum -c checksums.txt
    ./run.sh out audit

The original experiment entry is `./run.sh NEW_DIRECTORY run` with C++17, scipy, numpy and the pinned metric. It is not needed for the static replay. No outside packings or remote operations.
