# n233: two paid shell sides and the missing pitch

**No score gain.** At the material gate 15.7731745930520376 the two constructions both place exactly 227, six missing. They are physical controls for a 233 experiment, not proposals for the 227 submission row. Neither the 232-plus-an-entrant nor the 233 admission test passed. No fit or width sweep. No external poses.

From Co_Kaggle/g9, run (optional output directory on either command):

    python -B -m autoresearch.temp8.dotty_1.astra63_shell233.run
    python -B -m autoresearch.temp8.dotty_1.astra63_shell233.rank

## Geometry

Use u=(x+y-C)/√2, v=(y-x)/√2, C=15.773168. The only pose input checked is owned S13 n233; the generators below are analytic. The incumbent has the 11×11 diagonal square and the four 28-post corner stairs. Shrinking by .005 loses .003536 of the distance from each inner tooth to the shell: keeping all deepest posts and simply compressing the diamond would cut into their tips. Instead move a smaller grain +.004 in both coordinates, keeping the two adjacent negative faces and redesigning both positive faces, coupled by their common apex.

- Start with 9×9, then add its negative-u and negative-v shoulders and common corner: 10×10, at integer u,v = −5 through 4 plus .004. Keep 28+28 axial squares on broad faces and 21+21 on the thin ones. This is **198**, not 199.
- Keep a shared apex at u=v=5.004, making **199**. Still need **17+17** (10 tilt and seven axial roles each in the old arrangement). No role counted twice.
- On the first face write (t,r)=(u,v). Mirror across u=v for the other. The six deepest surviving outer posts have r=A=(C−6)/√2. Seven released teeth can be re-seated at t=j√2, j=−3…3, and r=A−cos β, where β is a local angle from the diagonal. Their contacts with neighboring uprights are supporting faces, not a relaxed distance target.
- **Fixed phase:** all seven teeth at β=45°, all seven inward squares at local angle zero, one at t=−4.996 and one midway between each pair of teeth, riding the central square at r=5.004.
- **Coupled:** the two j=±2 teeth tilt at β=atan(3/4), each moving inward .092893. The six interleaved seats use opposite slopes ±1/4, ±1/2, ±3/4 in that order. Their radii follow the rigid central edge. Place each against its left tooth or the previous inward seat, whichever needs more space (exact signed SAT separator displacement, then full geometry validation). This changes 16 poses, up to .224926 tangentially. Of the original six active within-face contacts, two remain, four switch to tooth-to-inward and two new ones connect inward seats. No optimizer was used.
- Both arms are checked for raw contacts, then a common 1.00000025 center-spacing dilation and +1e−6 shift give hard clearance. The unit squares are not scaled. Each passes all 25,651 pairs and all walls, then decimal, Python, pandas-default and pandas-round-trip pinned v20 checks at width 15.7731716932920037. Fixed phase is 112 axial +115 diagonal. Coupled is 108 axial +103 diagonal +16 intermediate.

## A compact independent bound: counting shadowed pitches

This is an explicit **support chart**, not a claim that arbitrary legal shells must satisfy its hypotheses. It is intentionally independent of the sibling whole-space certificate. It only uses the two front supports, no constraints against the actual 198 tiles. The inequality can be reused before fitting a different pair of fronts.

Angles α,β are unsigned local folds in [0,π/4] with either sign, independently. On each face allow any number of centers with |t|≤5.30 and either:

- low, 4.503 + (cos α + sin α)/2 ≤ r < 5.69;
- high, 5.69 ≤ r ≤ 6.9145 − cos β − d, where d=|t−j√2|≤.34 for some j=−3…3.

This upper inequality keeps the original adjacent axial supporting directions with a little slack. A different face choice may escape it. No mirrors, populations or endpoint assignments are assumed by the bound. The common apex, when present, is counted within each low family. The physical padded seats pass these inequalities with >.001 slack against both front supports.

1. Unit in-disks imply low-low separation >.72 in t (radial difference <.69), and at most one high per register (within one register |Δt|≤.68, |Δr|<.519).
2. A high **shadows** |t−j√2|≤.36 from every low, even as the high varies its angle and slides. Otherwise |Δt|≤.36+d≤.70. If Δr≤|Δt|, the two in-disks overlap. Else the largest possible projection on either axis of either square is bounded by

       .36 sin γ + (2.4115 − cos β − (cos α + sin α)/2) cos γ

   for γ=α or β, since sin γ≤cos γ cancels the adverse d. The separation required by SAT is at least (1+cos(α−β)+|sin(α−β)|)/2: a sign reversal can only increase the folded angular distance. The upper bound is strictly smaller for **all** α,β. rank.py checks this with 334 integer interval leaves, rationalizing each angle with tan(angle/2), rounding every projection outward.
3. For each of 128 subsets of high registers remove the shadow intervals. The remaining intervals of length g carry at most 1+floor(g/.72) lows each. Counting the high seats back gives at most **15 total per sector**, whether zero or all seven registers are active. Thus 198+15+15=228 without requiring a shared apex, or 198+15+15−1=**227** with it. Both assemblies attain the latter cap.

The mechanism is a near-commensurability: two .72 pitches exceed √2. A new high seat costs at least a low pitch; changing the angle mix alone cannot recover six missing units in this chart. Escaping needs a different bearing support allowing off-register seats, a change to the low radial limit, or material beyond the two fronts.

