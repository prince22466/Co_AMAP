# n730 admission check · an extra unanchored unit cannot enter these two n729s

**No 730, no score offer.** This check uses precisely the saved straight and free layouts of astra63_cut785, not all equally large selections. Both literal and guarded files are covered. It is independent of the four-anchor graph certificate: the new unit has no label, no prescribed center, and no angle restriction. The square container may translate in both directions. Its side is allowed up to **27.511840000**, just above the pinned 27.5118391340573894, hence also covering the 27.5091626 target.

| Existing 729 | Straight crop | Free cut |
|---|---:|---:|
| Fixed physical poses: new side necessarily | <0.84 | <0.75 |
| Fixed bearings: independent Euclidean center motions still excluding a unit | ≤0.10 | ≤0.16 |
| Arbitrarily re-angled existing units: independent center motions still excluding a unit | ≤0.03 | ≤0.10 |

These are certified exclusions at stated scales, not tight size estimates. No movement path, approach from outside, or motion-order constraint is assumed. The proof even drops nonoverlap constraints **between the old units**. In the last row only inscribed disks of those old units are required, so all 729 bearings are independent. If a legal unit is to be added to one of these states within this width, at least one of the corresponding motion bounds must fail or the retained roles must be replaced. This is not a new exclusion for a different n729 or for an unbounded redesign.

### Coverage

The center of an arbitrary entrant of side e contains an inscribed disk of radius e/2. For each axis, let pᵢ be an old center coordinate, hᵢ its half-width (1/2 for the arbitrary-spin relaxation), r the allowed center radius and W the side cap. With a freely translated box, every possible entrant center satisfies

    maxᵢ(pᵢ + hᵢ) − r − W + e/2  ≤  x  ≤  minᵢ(pᵢ − hᵢ) + r + W − e/2.

This follows from comparing opposite material endpoints, not from fixing a box origin. Sharper entrant projection widths are applied inside the orientation check. The four input SHA-256 hashes, source counts, row order and equality of paired bearings are checked. Corresponding centers in the guarded files differ by <10⁻⁶ Euclidean distance from the literal files. Thus the literal-input computation inflates each r by 10⁻⁶, including in the static case.

The coarse cover bisects each domain along the longer axis. In fixed-bearing cases it rejects a block if all four corners lie strictly closer than e/2−r to the same original square. Distance to a convex square is convex; thus this upper bound covers all points in the block. The test allows the square to move away by r. In the free-spin case only the old unit's radius-1/2 disk is used, replacing the criterion by a center-distance cap (1+e)/2−r. Obstacle lists may be shortened since a rejected region needs only a sufficient blocker. After at most 16 bisections the remaining small boxes are all checked across the entire bearing domain.

An entrant bearing is parameterized by q=tan(θ/2) in [−0.414214,0.414214], covering [−45°,45°] modulo square symmetry. On a q interval with midpoint q₀ rounded down to the integer grid, θ differs from 2 atan q₀ by at most the interval's length plus 10⁻⁹. A concentric square at this reference orientation with side rounded down from e/(1+interval length+10⁻⁹) is contained in every possible entrant on the arc. This uses |cos δ|+|sin δ| ≤ 1+|δ| and the bound 2 on dθ/dq.

For fixed-bearing blockers, any separation needs at least one of the eight signed normals from the blocker and the contained square. Each separation inequality is relaxed by the full motion radius. The script clips the coordinate box conservatively against the union of alternatives per blocker, rounding every endpoint outward. Conflicts across blockers are propagated only by necessary conditions. If the box is not yet empty the arc or coordinates split further. In free-spin charts it instead rejects a box when the distance from an old center to the contained square is strictly below 1/2−r for all center-box corners. All cases apply the actual reference-square wall projection in addition to the coarse domain. The intersection with the necessary wall conditions is safe even if the outer box can translate.

### Arithmetic and replay

Rational Taylor polynomials through degree 16 are used only for the recorded bearings, all of magnitude <1/2 rad. The remainder is below 10⁻¹⁸. Reference rotations use rational half-angle formulas. Centers, direction components and all spatial bounds are in 10⁻⁹ units. Projections are evaluated with integer products, support floors, and 100 additional nanounits of outward slack. This covers center and direction rounding (<10⁻⁹ per component), even after projection: blocker lists for the near-field tests have each local coordinate difference <4, dot/cross and support rounding cost <20 nanounits, and the reference direction components are rounded outward in effect by the same final slack. No numerical optimizer or solver status enters the proof.

| Chart | Coarse blocks closed | Residual center boxes | Angular/spatial leaves closed |
|---|---:|---:|---:|
| Straight, static | 1,448 | 8 | 71 |
| Straight, retained bearings | 1,655 | 13 | 162 |
| Straight, free spin | 1,866 | 4 | 289 |
| Free, static | 1,803 | 4 | 32 |
| Free, retained bearings | 2,026 | 12 | 163 |
| Free, free spin | 2,570 | 7 | 2,163 |

There were no open leaves. trial/admission.json retains the coarse cover's deterministic in-order blocker IDs, the residual center boxes and their local obstacles, and the refinement counts. The replay regenerates every proof from the four saved files with integer arithmetic and checks byte agreement, not merely the stored counts.

From Co_Kaggle/g9, after extracting the donor archive according to its README, with Python standard library and assertions enabled:

    D=autoresearch/temp8/dotty_1/astra63_admit730
    python -B "$D/admission.py" "$D/trial"

To save a fresh receipt, replace "$D/trial" with a separate directory and append --write. The pinned receipt hash is ab2285c625ccd9f70628b84d946e88b0f9a9aab54dd052d753a759c9d010701c.

