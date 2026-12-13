# n291 | Does a split edge pay for its own receiving rows?

**No.** Hard 279, not 291, inside 17.53053390593282. The staggered edge
recovers one unit relative to the centered straight edge, but the same gain
occurs with a translated straight edge. The finite upper certificate below
blocks all 12 missing payments, even when receiver retyping is allowed.
No new n291, no 290 + full receiving pocket, no stretch/score claim.

Replay from the G9 directory: `python -B -m autoresearch.temp8.dotty_1.astra63_split291.run`. Uses
only n291 from the SHA-pinned local S13, a single process/thread, and the
local pinned v20 routes. The script regenerates receipt.json, classes.txt
and the seven assembly CSVs. These are geometry controls, not submissions.

## One topology and its matched controls

Use u=(x+y)/sqrt(2), v=(y-x)/sqrt(2). Translate the low 5x5 diamond
(#40–64) and the upper retained 4x5 (#110–129), modulo rounding below
1e-10, to (4.15,4.40) and (7.38,9.63). Remove #105–109. Their five new
roles will now sit **between** facing panels, offset in v by a relative
sqrt(2). The available normal width is 8.46/sqrt(2)-4.5 = 1.48212337,
enough for one upright or 45-degree tooth, not both in the same cut.
In the shared span an upright center can reach x+y in
[8.55+5/sqrt(2)+1,17.01-4/sqrt(2)-1] = [13.08553,13.18157].
Use single-axis offsets (0,.065,.530527) in each direction on released
integer ranks so the middle phase can hit 13.13 at i+j=12.

Use C=17.530527 before positive clearance. The reproducible wall phases
in bank(7,6) supply 184 surviving upright centers outside the five ranks
i+j=10…14, not an assumption of 241. This makes 229 held. Each of five
edge roles has 36 options: bearing 0, +/-atan(3/4), or 45 degrees; normal
registration on either face or mid-lane; transverse shift -.125,0,+.125.
The released receiver ranks, plus oblique extensions outside the five
teeth, contribute 1,299 individually legal candidates using those bearings.
Require mutually compatible choices **together**, not two partial counts.

| 45-degree edge | Common v shift | Return incl. teeth | Total |
|---|---:|---:|---:|
| Center | 0 | 5+44 | 278 |
| Center | -.125 | 5+44 | 278 |
| Low face | -.125 | 5+44 | 278 |
| High face | 0 | 5+44 | 278 |
| High face | -.125 | 5+45 | 279 |
| Alternating high/low/high/low/high | -.125 | 5+45 | 279 |

These are all real placements. In the last two rows the 45 receivers are
upright, including x=3.5, y=8.5…11.5. We needed 57. All other rows use
the same receivers except (3.5,8.5), not new unrelated populations.

## Which change did the work?

At the v-high end, receiver #192 in the option table is (3.5,8.5).
Against the terminal 45-degree tooth, projection separation must reach
.5+1/sqrt(2). Over all allowed continuous normal offsets and v shifts
within [-.125,.125], the other three projection maxima are .36484,
1.04261 and .77666 or less (affine absolute maxima at rectangle corners).
Only positive x can work. Even the high face at v shift zero misses this
receiver by .00908730, so v must decrease by at least .01285137. Adjacent
teeth differ in u by at most .48213 < 1, so at fixed 45 degrees they need
ordered v shifts d0 <= d1 <= d2 <= d3 <= d4. Thus **every** tooth must
move back with the last one. Changing just #163 to #171 leaves .125
overlap with #127. The evidence supports a collective tangential handoff,
not a stagger advantage. This argument concerns that endpoint and 45-degree
edge only; the graph below also tests non-45 choices.

## Check and scope

classes.txt partitions the 1,479 options into 50 checked incompatibility
cliques. Edges mean same paid role or SAT gap < -1e-6 (121,624 edges).
Each bin contributes at most one; 229+50 is attained. After fixing the
five edge IDs, reaching 50 requires every bin, so remove choices that clash
with all survivors in any other bin until stable or a bin empties. The
first four rows empty a bin and attain 49. The bound is for this finite
catalog and exterior, not a continuous theorem about n291.

For all hard assemblies check every pair and wall before saving. Expand
only centers by 1.0000002 and translate by (1e-6,1e-6) to obtain strict
clearance; unit sides unchanged. Both 279 witnesses use side
17.5305303061054; 38,781 pairs each and all four pinned routes pass.
The unchanged S13 geometry measures 17.53553390593282 before padding;
the saved calibration is deliberately padded and not an improvement.

