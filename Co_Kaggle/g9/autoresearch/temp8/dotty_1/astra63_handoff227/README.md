# n227: transfer both free corner roles onto the limiting support

**No score gain.** The transfer works mechanically but makes the box wider. Both movers are on positive-pressure paths, the old two braces can be unloaded, and no unit is dropped. A different 44-role outer bound explains why simply paying these two roles does not shrink the structure.

## Reproduce from Co_Kaggle/g9

    python -B -m autoresearch.temp8.dotty_1.astra63_handoff227.run
    python -B -m autoresearch.temp8.dotty_1.astra63_handoff227.verify

The first command regenerates six hard controls and receipt.json (SHA-256 `9a66a21321bff00f31deea2971f312e7abbe27c7fe4c82fa1b30dae9984b8939`; 2.10 process seconds, peak RSS 111460 KiB here). The second rechecks 128 integer bounds from saved prices without invoking an optimizer. One local worker, deterministic seed 0. Owned submission_13.csv, n=227 only, original zero-based labels; pinned v20 notebook and input hashes in receipt.json. No other poses, submissions, or remote actions.

S13 side 15.563625652325179. Material 15.558625652325179. Normalize to the positive quadrant. Side lengths remain one. For strict all-pair and four-reader checks only, scale the centers by 1.0000002 and add 0.000001 to each coordinate. Every exported case passed 25,651 SAT pairs, walls and all four v20 readers (decimal, Python, pandas default and pandas round-trip) with minimum pair margin above 1.99e-7 and minimum wall margin above 1.09e-6.

## Derive the movable roles

For one fixed-bearing center at a time, enumerate the directional cones of the signed active contacts. Each tie is an OR, not a simultaneous pair of constraints. Testing each exposed angular interval and its boundary rays gives two 2-D mobile centers, **#57 and #71**; seven further centers (#48,65,84,169,173,193,200) can initially slide only on a ray. This is a local, fixed-neighbor observation, not a global rigidity claim. For example, #57's diagonal contact with #64 can remain separated in x while moving up. Arbitrarily committing the tied y normal first would incorrectly reduce its mobility. The free control translates both centers by .02 along their two open cones, keeping all other labels unchanged.

The old corner brace is #64→72→78. At the old bearings, billing .005 clearance on each raises the minimum signed-graph width by .005375236855. The dual values .536075 and .538973 on those two constraints explain this cost. The two mobile roles carry zero pressure in that control.

## Build and pay a different fork

Use h(a)=(|cos a|+|sin a|)/2 and d=abs(angle of #65).

* #57 is seated against #56 and the floor at (1+h(a),h(a)). To activate the #65-facing normal (sin d, cos d), maximize the forward reach of #57 along that normal. On this bearing branch the variable part is (sin d+cos d) cos a + cos d sin a. Thus a=atan(cos d/(sin d+cos d))=28.604828°. This is a pressure test rather than a claim that the most aggressive support is optimal for width.
* For #71 use the opposite hand: intersect x=h(b), y=2+h(b) with tangency to the original #78. The root between −55° and −45° is b=−50.550786° (same square as +39.449214°). This establishes the initial orientation, not a held final center. In the actual transfer #71 slides **up** the wall, no longer rests on #64, and carries #72 and #78 together.

Each arm has the same 227 displacement variables in 2-D, fixed chosen angles, width objective, ±.35 centered movement allowance and the same .005 clearance bill on both old supports. Freeze the closest signed separating normal for pairs of original center distance below 2.6 except for the explicit mobile-role choices in relay(). Optimize this bounded contact system once with and once without the bill. Every returned count uses true SAT and the complete wall check, not just those selected normals. No general polishing. The individual-role ablations isolate the origin of the cost.

| Arm | No clearance bill, signed minimum | Billed nominal | Billed hard v20 side |
|---|---:|---:|---:|
| Original bearings | 15.5636256523 | 15.5690008892 | 15.5690038030 |
| Only #57 | 15.5673370268 | 15.5719591594 | 15.5719620738 |
| Only #71 | 15.5874325851 | 15.5874325851 | 15.5874355026 |
| Both | 15.5876923301 | 15.5876923301 | 15.5876952476 |

With both active, the old braces have true nominal gaps .005 and .03894727 and both prices **zero**. Removing the bill entirely leaves the same signed minimum. Meanwhile #57→65→66 carries .149155 and #58→65→72←71 carries .331726. #71→78 carries .334328, and the left wall at #71 carries .512949. These are one nonnegative LP dual, not unique physical forces. The new fork really takes the load. It is the #71 wall-to-fork transition, not the extra #57 rotation, that contributes nearly all the width penalty.

## Why freedom of all bank centers is insufficient in this chart

Delete both old brace links entirely from a new relaxation. Even omit #64 initially. Keep only the 44 centers of rules(), allowed anywhere in the box. Two 16-link NE-directed runs lead from #78 to #30 and from #66 to #35. Additional signs give the lower fork and upper elbow. Rows supply only four exit inequalities:

* x58 ≤ W−12.5 from the 13-unit bottom row, x67 ≤ W−11.5 from the next 12;
* y67 ≥ 1.5 from #59 below it, and x31 ≥ 11.5 from the 12-unit top-left row.

Also #57 clears an upright to the left: x57 ≥ 1+h(a). Only these exit inequalities are used, not other original bank centers or bearings. check_chain() verifies the corresponding supports in the new assembly. Within the 46 directed links, six junctions have two alternative signed separators each: #71/72, #71/78, #57/65, #65/66, #37/30, #42/35. Enumerate all 64 choices. Other signs are specified in rules(). These need not be tight contacts.

The 44 bearings are the new two-rotation bearings with independent ±.00005 radians; alternatively ±.00045 if each listed link has center distance ≤1.5 (the actual paired build has maximum 1.264). For angular loss t, a moving unit normal loses at most distance×t in projection; the unit-square threshold (1+|cos Δ|+|sin Δ|)/2 loses at most t for two angles moving by t each. So a .0012 discount covers either case through W=15.563626. Wall and #57 endpoint half-widths receive .00025 discount. All center restrictions other than the listed ones are dropped.

* **32** choices already require W≥15.57545046. The signed branch containing the actual two-role witness belongs here.
* For the other **32**, even W≤15.563626 forces x72≤1.322494 and 1.107924≤y72≤1.849773. The wall also gives x72>.700. Reinstate #64 with **arbitrary bearing**, anywhere x∈[.5,1.35], y∈[1.35,1.65]. Their squared center distance is bounded by .825²+.545²=.977650<1. The inscribed unit-diameter disks collide. The apparent escape of #72 is a translation through #64, not a free return.

Thus changing only the two mobile contacts cannot convert this particular fork into a gain. A prospective new branch must also leave a signed-link/angle guard, break the bank exit conditions, or rehome #64 outside this region. This is not a universal bound on n227 or on unrelated arrangements of these two mobile squares.

### How to audit the numerical bounds

For Mx≤b, 0≤x≤16 and cost vector c, nonnegative multipliers λ imply

    c·x ≥ −λ·b + 16 Σ min(0, c_j + (Mᵀ λ)_j).

Build an outer relaxation using a 10^9 denominator, rounding each nonzero coefficient down with a further unit of slack and each bound up likewise. Round the candidate dual prices to nonnegative integers at the same denominator. verify.py recomputes all residual penalties and bounds with Python integers at 10^18 denominator, rejecting any shortfall; the original trig coefficients are guarded binary64 evaluations. No feasibility status, assumed exact stationarity or MILP gap proves the exclusion. There are 64 width bounds and 3 endpoint bounds for each of the 32 remaining branches.

