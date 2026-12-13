# n184 | Folding the upper-left arm of n182

**No 184, and no viable 183.** A reflected 21-square crown with a
regenerated mixed-bearing hinge holds 179. The straight crown restores 182
on the same budget. Neither count is a score improvement.

From the G9 directory run `python -B -m autoresearch.temp8.dotty_1.astra63_fold184.run` on one core.
Only the pinned local S13 n182 poses enter the construction. All CSV files
are geometry controls, not proposed submissions.

## What was moved and what had to be paid

Normalize the source bounding box to the origin. Nominal C=13.994992, donor
L=13.970916436214738, gate 13.995. Shift the upper-right axial bank
(x>5 and y>6) by C-L along both axes. Preserve the broad bottom branch
including the leaves #137/147/148. Release the 30 roles x<5, y>7 from
the donor. Of those, the 21 above y=9 form the turning crown. Its **nine
uprights and twelve tilts** all return physically. In both tests move it up
by C-L; in the folded version also map x to C-9-x and negate the angle,
moving the right-hand upright border to the left. The two resulting
hosts each have 152+21=173 units. They each need **11** more to make 184.

The other nine original roles are #114,115,135,136,149–153. Simply keeping
them with the folded crown makes five clashes, including #134 into #153
by .59100. Construct the hinge again instead of counting cleared pockets.
At the left, the fixed #6 top is y=7 and #134 bottom is C-5=8.994992.
On their common x=.5 the feasible y interval for an upright center has
length .994992, **short by .005008** for two upright centers. A stagger,
not another aligned unit there, is required. The actual folded hinge
returns upright shoulders at (.5,8.494992), (1.524076,8.612573), and one
+18° below them. The right notch holds two −23.4° and one +23.4° square.
All six occupy the same checked geometry. The straight hinge has all nine
tilted returns, two of them newly registered.

## Same finite construction in each arm

Use the ten angles in receipt.json, including the two grain signs and
upright. For each bearing construct candidate centers at intersections of
two host contact supports, including x=0 wall contact. Also seed any legal
old hinge centers. Add one layer of host support × previous candidate
support intersections. Require real contact at each generating support,
filter by every host square and wall, and deduplicate. A generator need
not survive as the final neighbor. No later full-layout fitting.

| Crown | Registered options | Left / right maximum | Simultaneous | Total |
|---|---:|---:|---:|---:|
| Straight | 5,196 | 4 / 5 | 9 | 182 |
| Folded | 5,016 | 3 / 3 | 6 | 179 |

Split *options*, not the final physical problem, at x=2.25 for an upper
bound. Inside each pod, two vertices are adjacent only when their unit
squares pass separating-axis testing, with a 1e-10 nominal tolerance.
Drop a vertex if its open compatible-neighbor set is contained in an
already retained vertex's: a same-pod clique can then replace it without
losing count. Exhaust the remaining graph by clique search with greedy
color upper bounds (at most 466 recursive calls in any pod, cap 30,000).
This substitution is **not** assumed to preserve cross-pod compatibility.
For actual returns solve two joint menus, first-generation candidates and
pooled retained options, each capped at 50,000 calls. The best actual
placement in each arm attains its summed upper bound. These maxima are for
the generated nominal contact choices only, not for arbitrary geometry.

Each of the six saved assemblies, including both hosts and the unchanged
and opened controls, is checked on every pair and wall. The saved version
expands centers by 1.0000002 and adds (1e-6,1e-6) for clearance, leaving
side-one squares unchanged. Both final placements measure 13.9949945989984,
passing all four pinned v20 routes, with 15,931 folded and 16,471 straight
pair checks. See receipt.json for the exact labels, returned coordinates,
registration counts, gaps, file hashes and parser outcomes.

