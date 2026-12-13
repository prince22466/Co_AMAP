# 115 squares: changing both grain endpoints helps, but none of three train profiles can reach 115

**No score offer.** At side 10.98, S13 already fits 109 (side 10.94928958); 110 fits in 10.99678340, not in this tested box by that witness. The n=115 S13 score uses side-11 grid fallback. Two initially dense, connected row banks produced 99–100 mixed tiles. Even granting continuous tangential slides of one full tile pitch to every row, the tested three profiles have guarded upper bounds **114, 113 and 112**. Retire these bearing/rail profiles instead of refining their tangential phase grid.

## Geometry

Every row is a dense contiguous train: unit squares at pitch 1.000012, all sharing that bank’s bearing. Bank A enters at the low longitudinal wall intersection, Bank B at the high longitudinal wall intersection. Every row may end independently; row lengths and start phases are optimized jointly on both sides. One train can take a notch from the other bank and neighboring trains can end at different depths. The mixed-integer model requires consecutive active rows in each bank and longitudinal overlap between neighboring train footprints, so each bank is a connected group up to the stated micro-clearance. It requires ≥13 tiles from *each* bank as a diversity test. There is no global straight-seam constraint or frozen donor, and there is no shell, strain field, or pointwise slice objective. Allowing trains to start in the open middle of the box is outside this model.

**Necessary target checks:** 115/10.98²=95.39% coverage. Axis grid stabbing alone says ≥15 nonaxis tiles; the stronger project chord screen needs ≥31. With h=10.98/11+1e−8 and f=min(1/c,(c+s−h)/(cs)), f=1 on axis and the lowest per-angle value is ≈0.832063 at 45°. Necessarily sum f≤10·10.98=109.8. For the actual two-bearing profiles, 115 tiles would need at least 33 members of the 36° bank in the axis/36° profile and 21 members of the −40° bank in the 5°/−40° profile; the 12°/−27° profile already passes this particular histogram screen for any mixture. The 13-member minimum is **not** a sufficient condition for 115. The incompatibility bounds below do not need that artificial minimum at all.

**Calibrated staggered junction:** two rows on each side meet at different depths (left capacities 1/2, right capacities 3/2); the right bank bears 1.5° relative to the left. With interior-shifted endpoints fixed, the best count is six. Freeing the left side alone or right side alone still gives six. Freeing both reaches all **eight**, a mixed-bearing physical layout accepted by the three pinned v20 routes. The score for eight is not being improved.

## Real test: establish population before attempting an unconstrained polish

| Bearings | Largest single-bank population available with phase choices | Mixed fixed phase | Mixed with 5 phases/row | Continuous profile cap |
|---|---:|---:|---:|---:|
| 12° / −27° | 105 | 94 | 100 (81+19) | 114 |
| 0° / 36° | 100 | 95 | 99 (62+37) | 113 |
| 5° / −40° | 101 | 94 | 100 (18+82) | 112 |

Pool phases are 0.38, 0, 0.22, 0.59, 0.78 from the entry wall in unit-length coordinates. All six mixed incumbents are v20-accepted on decimal, round-trip and default parser routes. Fixed-phase counts were numerically closed; the eight-second multi-phase solves timed out, so the 99/100 are incumbents, not optima. Every returned count is ≤100 and every returned side >10, so it cannot beat even the available size-10 grid at its own count. No costly free-pose fit on a start already nine or ten tiles behind the intact donor.

## Why finer per-row phase cannot reach 115 here

1. A selected prefix of length k occupies k successive unit squares. For all allowed phases s in [smin,smax] along its growth direction, its physical train hull contains the *same* rectangle, width 1 and length 1+(k−1)·pitch−(smax−smin). smax is truncated by the last tile’s wall bound. For deep trains this rectangle is substantial even after allowing a full pitch of continuous motion. The body spans actual tiles **except for thin internal gaps**.
2. Inset each common rectangle by r=0.00035 on every side. If two inset rectangles overlap, a radius-r disk lies in both uninset bodies. Each of at most k+l−2 gap strips intersects the disk in area at most 2r·(pitch−1). The total strip area is <πr² for these train lengths (checked from the largest eligible row), so actual tile interiors of the two trains must overlap. We declare a conflict only with >1e−8 positive separating-axis margin. Geometric support and wall computations are floating-point with conservative guards, not directed-rounding interval arithmetic.
3. Give every possible row-length threshold (row,k) a node. A k-tile train selects its first k such nodes, so total selected nodes equals total tiles. Match disjoint threshold pairs across banks whose proxy bodies must clash. Each matched pair loses at least one node, independently: cap = eligible nodes − matching size. This is a safe upper bound even without row connectivity, without ≥13 per bank, and even ignoring prefix consistency as an optimization constraint. The unsplit counter/axis-tilt/gentle-steep caps are 117/113/112.
4. For the counter case only, split selected rows’ unknown phases into [0,pitch/2] and [pitch/2,pitch], recompute threshold footprints and exclude thresholds impossible at the larger lower phase. The eight terminal cases cover all possible continuous phases of all trains. Their worst matching cap is **114**. See split_receipt.json or recompute with split.py. These are bounds only for the three specified bearings, transverse offsets/rail spacings, pitch, and entry-wall origins at L=10.98 with the stated numerical wall margin; not general n=115 lower bounds.

## Replay

Set PYTHONPATH to the project’s pinned evaluator parent and existing seam, analytic, interlace, lattice and growth utility directories. Use OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1.

    python check.py continuous
    python trains.py gate

Optional: python trains.py counter in a scratch copy; wall-clock-bounded mixed-integer incumbents may differ by compute load, so use the frozen CSVs to reproduce the reported layouts. All pose CSVs are x,y,angle_radians. No external tile coordinates or competition upload.

Independent replay matched all saved v20 routes, unsplit matchings, and the eight-leaf case tree.
