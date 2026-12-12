# n39 — free the entire four-seat stop

**Exact scoped cap: 38.** Keep the positions and bearings of only 34 units from ../astra63_support39/trial/rotated_38.csv. Remove the upright stop #6, its immediate lateral support #2 and the two seats #5, #4 above it. Allow **five** replacements of arbitrary position and arbitrary rotation anywhere in side 6.805722083068654, including the missing #34. Labels apply only to the baseline: the proof imposes no replacement identity, orientation, prior face, proximity to a vacancy, or order. The 34 may translate together; no changes of their relative poses or rotation of the entire retained set. Board context 255b8e7. This is not a global upper bound.

Both ways to spend the four available units work. The original restores #2,4,5,6. The control in trial/swap_38.csv restores #2,4,5,34; 37 triples remain byte-identical. With u,v the forward axes of #35 and #32, the new center solves

    u·(P34−P35) = v·(P34−P32) = 1.000001

at their common bearing. Its center is (4.802288357924,3.120938251957) in the aligned box. It clears the other 37 by at least 0.00000099999, but overlaps the nominal removed #6 by 0.01615414219 on the best SAT face. Both 38s pass all four pinned v20 routes at **6.8057206830686554**. This overlap alone is *not* the no-go. The proof below shows the fifth unit cannot be restored even by completely rearranging all five free seats at once. No submission or score change.

## Why a new siding cannot restore five

Coordinates are CSV center + 6.805721083068654/2 in each direction. The opposite flat supports #11,16,17 bound any common translation by 0.000004 per coordinate, so after aligning retained centers, all new centers lie in [0.499996,6.305726]².

1. **Find the actual forced roles.** Every new center is ≥0.5 from the interior of every fixed square by the inscribed-disk condition. The 353-leaf cover in chain.py checks that all otherwise eligible points belong to these five boxes:
   
       D   [4.740,5.330] × [3.100,3.830]
       C   [5.050,5.690] × [3.820,4.562]
       R   [5.679,6.30573] × [4.260,4.350]
       M   [5.145,5.410] × [4.554,5.405]
       T   [5.220,5.312] × [5.395,6.310]

   Each has diameter strictly below 1. Five mutually disjoint units have centers at least 1 apart. Thus there must be exactly one center in every box, even allowing a substitution elsewhere on the board. A second 710-leaf cover tightens these domains, discarding a rectangle only if every point is too close to a fixed square or is less than 1 from every point of another compulsory role. The exact bounds and disjoint covering steps are recorded in receipt.json.

2. **The upper pair supplies a ceiling regardless of tilt.** After tightening, M,T have x in [5.24,5.31], C has x in [5.10,5.38]; their centers are ordered C,M,T in increasing y. On every vertical line x in [5.11,5.43], all three chord intervals contain their respective center heights, since all transverse distances are below 0.5. For M,T these distances are ≤0.20. A unit square with folded angle a, c=cos a and s=sin a has vertical chord ≥1 for transverse distance ≤(c+s)/2−cs. This follows by intersecting the two rotated coordinate strips: chord length is the smaller of 1/c and ((c+s)/2−distance)/(cs), with the upright case immediate. Writing t=c+s, the threshold (1+t−t²)/2 is minimized at √2, giving (√2−1)/2>0.20. So C cannot reach y=4.80573 there: two units of chord must fit above it. The rectangle [5.11,5.43] × [4.80573,5.10] is forbidden to C.

3. **The right seat and stop cannot change sides.** Against fixed #3 and #1 the R square necessarily contains the rectangle [5.8058,6.43] × [3.8058,4.8056] (28 closed orientation arcs). Against this rectangle, the ceiling above, #29 and #3, the C square necessarily contains [4.820,5.550] × [3.808,4.340] (39 arcs). These are implications of coexistence; no assumption that R,C remain upright or continue to use an old separating face.

4. **D cannot coexist.** Against the obligatory C rectangle plus #35,32,29,30,3,33, no unit fits anywhere in D, at any bearing (11 arcs). Thus the simultaneous five-seat recovery is impossible. The new physical 38 demonstrates that a full unit can occupy D *instead* of C, so this is not just the previous fixed-vacancy result.

## Guard and independent check

- Integer scale 10⁹. An excluded center rectangle has an upper bound on distance to a fixed square via worst absolute projections onto both local axes, subtracting 0.5 and taking positive parts. If the squared sum is below (0.5−0.0000014)², every center fails. The alternative peer test uses the farthest cross-box coordinate differences with a 10⁻⁹ margin.
- Each angle arc of half-width r contains the following **inner approximation for every square**: a midpoint-bearing square of side 1/(1+r), since cos d+|sin d|≤1+|d| for |d|≤r. The code uses 355/113 as an upper bound for π, rounding the side down. For disjointness all eight signed-axis alternatives against each fixed rectangle are kept; the hull of surviving coordinate projections is rounded outward. A leaf either has no possible center or every surviving midpoint square contains the required rectangle, checked at all extrema. These checks cover continua, not a grid.
- All axes are rounded from 24 terms of the sine/cosine Taylor series on |angle|≤1. Rounding the recurrence gives absolute term error <3×10⁻⁹ by induction and each component error below 4×10⁻⁸. The resulting projection errors on both bounded coordinates (<7 each), center errors ≤0.5×10⁻⁹ each, and half-extent errors from dot products of rounded bases sum to less than the 1.4×10⁻⁶ guards. SAT thresholds are relaxed downward; inner containment is tightened by the same margin.
- clip.py rechecks the angular result using separate rational geometry, not the hull contractor. For every saved arc, it reconstructs vertices from the original CSV using rational Taylor expansions through degrees 18/19 rounded to 10⁻¹⁴. It clips polygons against every possible signed-axis separating half-plane with 10⁻⁸ relaxation. All points of all surviving polygons imply the claimed inner rectangles (linear inequalities at vertices). **17,088 half-plane clips**, zero polygons survive D. See trial/clip.json.

## Replay


Extract `n39_close_evidence.tar.xz` and the preceding `n39_evidence.tar.xz` from `autoresearch/temp8/dotty_1` into that same directory from G9. Closing archive SHA-256: `703350badff907a10df3549d072a5d613c597cde466a6896e4a7d550d1922354`.

From G9 with the pinned evaluator (or from the scratch temp8 working root; adjust D to dotty_1/astra63_chain39):

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    D=autoresearch/temp8/dotty_1/astra63_chain39
    M=autoresearch.temp8.dotty_1.astra63_chain39
    python -m "$M.chain" "$D/trial" --verify  # add --certificate-only for stdlib geometry only
    python -m "$M.clip" "$D/trial" --verify
    python -m "$M.chain" "$D/replay"
    python -m "$M.clip" "$D/replay"
    python -m autoresearch.temp8.dotty_1.target318.witness_audit "$D/replay"

The local pilot stops here. It excludes only this retained set at the stated gate and smaller widths, not other 34-seat structures or a changed pair of lower supports.

