# n264 → 265: send a paid slot through a seven-position link

**No 265.** The new link really carries eight where there were seven; each bank loses at least one of its return positions in this menu. No whole-box fitter. No submission. The S13 n265 width 16.77817459305204 is scalar context only. Source poses are exclusively the pinned S13 n264, never n265.

Reproduce from Co_Kaggle/g9: `python -B -m autoresearch.temp8.dotty_1.astra63_birth265.run`. One process, single-thread math, no randomness (seed field 0). On first run 2.10 process seconds, peak RSS 111640 KiB. Expected receipt.json SHA-256 `fe0c5896f6cdd80015eb3502204ceb0cffc31640e7b5f5f376a8668846a84490`. Archive includes all five physical CSVs. Input and evaluator hashes in receipt.json.

## The two-bank handoff

The donor measures L=16.772168302260265. Normalize its lower-left bounding corner to (0,0), fold bearings mod π/2 and center in C=16.776993 to get Q, before the final positive-clearance transform. IDs below are zero-based original row indices.

Two pockets have suggestive but differently registered horizontal slack: #16→23 leaves .767392362 beyond 1 in x and #115→116 leaves .681080743. They cannot simply be summed. We keep 247 original seats, taking out three sets:

* link: 114,105,104,109,110,115,116;
* west: 5,16,23,15,31,166,175;
* east: 77,82,97.

The control restores the original seven links, then solves both bank menus. In treatment, Xᵢ for i=1,…,7 is axial at (Q111.x−8+i, Q114.y); X0 is a raised left stop. The x shift draws on the east gap; X6 conflicts with #97 and X0 conflicts with #175, so both costs are charged before counting. For raised X0 use (X1.x−1,Q174.y+1) upright. The two other X0 options are distinct **three-face** transitions at angle −t:

    s=sin(t), c=cos(t), g=(1+s+c)/2; n=(s,c), m=(c,−s)
    n·X0=n·Q174+g ; m·X0=m·X1−g ; X0.x=Q176.x−g .

Eliminating X0 gives a s²+b s c+s+d=0 with a=Q174.x−X1.x+1, b=Q174.y−X1.y and d=X1.x−Q176.x. The polynomial in tan(t/2) has coefficients [d, 2(1−b), 2d+4a, 2(1+b), d]. Both roots in (0,π/4) were used, t=.05933343928 and .44374930698 rad. X0 makes all three designated contacts but crosses #31 by .0151922 and .169502 respectively. That old contact is **not** silently retained.

## Returned seats and matched control

Each bank sees the same generation rules per arm: centers in [1.1,5.75]×[8.15,10.75] west or [9.5,12.35]×[5.75,7.65] east. Admit old free-role positions and intersections of two actual supporting lines of nearby seats / walls, with menu 0, Q5/Q16/Q77/Q97 angles, −Q97, ±each root. Propagate two steps in the four signed unit directions of a seat's own frame. Keep nominal legal positions under all held seats, deduplicate rounded (x,y,angle) to nine places, then solve the finite SAT conflict graph exactly via bitset branching with coloring upper bounds. Ordering favors alternatives, not extra objective credit. The two regions cannot touch; the full selected union is also checked. This search does not exhaust off-menu placements or all bank choices.

| Arm | Held incl. links | West menu → paid | East menu → paid | Hard | Upright |
| --- | ---: | ---: | ---: | ---: | ---: |
| Source calibration | 264 | — | — | 264 | 186 |
| Unchanged link | 254 | 322 → 7 | 15 → 3 | 264 | 187 |
| Raised | 255 | 248 → 6 | 16 → 2 | 263 | 187 |
| Shallow | 255 | 247 → 5 | 16 → 2 | 262 | 182 |
| Steep | 255 | 242 → 5 | 16 → 2 | 262 | 182 |

The shallow arm reuses eastern #97's +.123721715 rad at a new western seat (3.931874,8.560294); a −.059333439 rad role takes the east (11.245811,7.243299). The steep arm instead uses −.059333439 rad at (3.956811,8.593984). Neither handoff pays for both displaced shoulders and the extra position. The 264 control has no demonstrated fresh receiving seat.

All nominal positions, menu counts, conflicts, branches, root coefficients and contact residuals are in receipt.json. CSV row order is held_order (247 original IDs ascending), then the seven or eight link roles in order, west, east. Only the source CSV uses original order. For export transform **centers only** to 1.0000002·center+(1e−6,1e−6); units retain side 1. Verify all pairs and walls, including ≥1.9e−7 SAT clearance, then decimal, Python, pandas default and pandas round-trip through pinned v20. All four reconstructed arms span 16.772171456693923, below both 16.7770 and 16.77317459305204, but count, not span, is the failure.

## Why the first lost support cannot simply rotate back

Idealized lemma: A,B are upright unit centers separated by (δ,2), 0≤δ<1. Another center lies in their coordinate rectangle. For a genuinely oblique third tile choose its northeast axis (b,a), a,b>0, a²+b²=1. Each separation vector up through that tile has nonnegative components (d,y) with d≤δ. Write g=(1+a+b)/2>1. A horizontal separator fails (d<g). If y<g then the orthogonal oblique axis fails too, since |−a d+b y|≤max(a d,b y)<g. Thus y≥min(g,(g−b d)/a). The sum of the two heights is concave as a function of d with the other horizontal displacement δ−d, so its minimum is attained at an endpoint. This requires

    2 ≥ g + min(g,(g−bδ)/a), hence
    δ ≥ ((1+a)g−2a)/b = (1+x³)/(1+x²), x=b/(1+a).

The minimum occurs at x³+3x−2=0 and is .89410745697. The nominal #174→31 displacement (.77216830226,2) falls short. At the two actual root tilts the additional height needed is at least .0134832 and .0904771 even with arbitrary x in this rectangle. This statement concerns the ideal two-pitch upright pair; input residuals in height and angle are ~1e−14, negligible for the two finite tests. It is not a uniform angular exclusion under nonzero tolerance.

An additional all-bearing chamber test shows why restoring #97 or #31 to the surrounding old contacts would fail even if moved. For a cell in (x,y,t) with halfwidth h, a rotated square's Hausdorff movement is bounded by ρ=hypot(hx,hy)+sqrt(.5)·ht. Reject the entire cell if some held neighbor overlaps at the cell midpoint by more than ρ+guard+1e−9 on every SAT face. This is the distance to the complement of the convex midpoint Minkowski obstacle, minus a bound on either shape's movement. Subdivide eight ways otherwise, starting at ±π/4. The extra guard is the allowed Hausdorff motion of that neighbor. The check uses double precision with explicit margins, not formal interval arithmetic.

* East [10.5,12]×[6.5,7.8] against #59,77,82,98,X6: empty with guard .020, level 9.
* West [4.5,5.75]×[9.2,9.85] against #15,32,176,X0: empty with guard .005 at shallow (level 9) and .020 at steep (level 5).

These last checks are **conditional** on keeping the named supports. The paid search actually releases #77,82,15 and more. The chambers establish why support exchanges are necessary, not a global cap on n265.

