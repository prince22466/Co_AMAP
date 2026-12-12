# n172: a wall-to-wall obstruction without absolute center boxes

**No 172 endpoint. Park this chart.** Retuning the vacant square alone is not enough. At the material gate, even after freeing the wall registrations and allowing every separating face to change, a unit entrant would require at least one of the following:

* Reverse the longitudinal order of a listed pair.
* Move one of 59 exterior pairs more than **0.175** relative to the other member along the pair's tangent.
* Move the entrant more than **0.200** tangentially relative to one of #10, #11, #20.
* Change a participating exterior bearing.

These are necessary alternatives, not sufficient conditions for escape. They are relative to the actual verified 171+gauge and its inherited label assignments. A new topology or new angles are not ruled out.

## Domain and numeric results

Use the saved 171-unit witness from ../astra63_sector172/trial/changed_171.csv and the recorded center of its 0.96961 diagnostic gauge, #108. The gauge is only a reference point, never counted. Every retained tile is a unit square. The **new entrant is a full unit square with arbitrary bearing**. The disk-only row also holds for a disk of diameter one.

For a listed directed pair i→j let n be the published reference normal, t its +90° rotation, d the new center difference and d₀ the saved difference. The conditions tested are n·d ≥ 0 and |t·(d−d₀)| ≤ r. The latter is a relative tangential displacement, not a displacement of one center or an axis-aligned radius. The normals are projection directions; the SAT face is **not** required to remain n. Neither normal travel nor the absolute positions of any tiles are bounded beyond the enclosing square. No frame is held fixed. No contact is required to remain tight. Unlisted pairs and unused material are ignored by the bound. Only the participating exterior tile bearings are held; #14 does not occur in any certificate.

| Guard | Exterior r | Seam r | Disk part | Angular surplus | Certified lower width |
|---|---:|---:|---:|---:|---:|
| Disk only | 0.120 | 0.266 | 13.611008382 | 0 | 13.611008382 |
| Gate | 0.175 | 0.200 | 13.607652654 | 0.002210221 | 13.609862875 |
| Source | 0.130 | 0.140 | 13.610592343 | 0.004207410 | 13.614799753 |

The material gate is 13.60968985328 and the admitted S13 width is 13.614689853283598. Values above are rounded **down**. The guards use their own listed subsets. The gate proof has 59 exterior links, 3 entrant links, 10 wall inequalities and just 59 labels including #108. The other proofs each use 69 exterior links, 3 entrant links, 12 wall inequalities and 67 labels. Three terminal integer sums, 240 rows in total. No fitting or second rescue was attempted.

The first row separates wall capacity from the detailed shape of the entrant: when the outer links retain their relative positions to 0.120, even the inscribed disk cannot occupy that ordered strip at the gate. In the wider-slip test, the base part does not itself rule out a disk. The extra directional extent of a **square** supplies the contradiction. A bound below the gate is not proof of disk feasibility.

## Why the projections work

For an exterior pair, take all eight signed unit axes f from both squares. Either square's separating threshold on any such axis is h = (1 + |cos Δ| + |sin Δ|)/2. Write c=f·n, u=f·t, and t₀=t·d₀. A valid separating face implies

    c (n·d) ≥ h − u t₀ − |u| r.

If the right-hand side is positive, a nonpositive c cannot work because n·d ≥ 0. Minimize the implied longitudinal bound over every possible face, falling back to zero if any right-hand side is nonpositive. This is a linear necessary inequality and permits true support switches. The weight proof uses only pairs with positive bounds.

The three seam directions and tangential offsets from the archived gauge are:

| Label | n | t₀ |
|---|---|---:|
| 10 | (+0.689113808, −0.724653130) | +0.015191843 |
| 11 | (+0.689113808, +0.724653130) | −0.233499176 |
| 20 | (−0.724653130, −0.689113808) | −0.078545869 |

These n are actual exterior square normals toward #108. For seam allowance r, the overlap strip |t|≤a about the entrant center lies within each facing edge because |t₀|+r+a<1/2. Respectively choose a=0, 0.0664 and 0.1264. In that strip an inscribed disk reaches back 1/2. Hence n·d≥1 regardless of bearing. For a square let θ∈[0,π/4] be its angular misalignment modulo π/2 from the face. The maximum backward extent in the strip is

    min((cos θ + sin θ)/2, 1/(2 cos θ) + a tan θ).

This follows by clipping the extreme vertex to the strip edge if necessary. Both terms are nondecreasing. Up to δ=0.050265 radians the vertex lies outside the strip whenever a≤0.1264, so the second term is at least 1/2+aθ. By monotonicity n·d≥1+a min(θ,δ) for every angle. This condition is necessary: if the entrant center is ordered outward but the backward extent reaches strictly across the facing edge, an interior segment in the strip intersects the exterior square.

The normals at #10 and #20 coincide modulo π/2. Their angular distance from #11 modulo π/2 is 2.88°, strictly greater than δ. By the triangle inequality the two corresponding capped misalignments sum to at least δ. For nonnegative weights λ, the unavoidable surplus is therefore at least

    a δ min(λ11, λ10 + λ20).

No angle bins or small-angle assumptions are used.

## Verification and files

Each proof file lists rows [i,j,k,turn,weight]. For an exterior pair, n is the first axis of tile k rotated by turn quarter-turns. For a seam pair j=108, k=i. When i or j is −1 the row is a near- or far-wall inequality respectively; turn 0 and 1 designate x and y. Labels refer to the inherited n172 indexing, not row offsets in the 171 CSV.

The verifier uses rational Taylor sums through degree 25 for the stored radian headings, rounding directions on a 10⁻⁹ grid. Products are evaluated with integer arithmetic. Exterior thresholds lose 10⁻⁶ before angular projection to account for rounding; the positive divisor is increased by 10⁻⁷. The final row is weakened by another 10⁻⁶. These margins exceed the normal and reference-coordinate rounding error: at most 10⁻⁹ per bearing component, four such errors for a dot product, and offsets bounded by 14 per coordinate. Seam strip membership also has a 10⁻⁶ guard. All directions, rows, offsets, positive weights, archived witness hashes and exact sum inequalities are checked afresh.

Summing the weighted inequalities leaves a width coefficient and tiny residual center coefficients c. Since candidate centers lie in [0,14]² for all widths of interest, subtract 14 times the sum of positive c before dividing by the width coefficient. The verifier rounds the angular bonus down and checks the lower bounds by cross-multiplication. Floating optimization only chooses proposed nonnegative weights during optional construction.

From G9:

```bash
D=autoresearch/temp8/dotty_1/astra63_seam_guard172
python -S "$D/guard.py"                  # standard-library integer/rational replay
# Optional regeneration, one solver thread:
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python "$D/guard.py" --build
```

See summary.json for all label sets, exact scaled bounds, margins and proof hashes. The 171 witness was already audited through all four local v20 parser routes in the source directory. No new packing or score is claimed.


## Restore the checked evidence

From G9, first extract both `autoresearch/temp8/dotty_1/n172_final.tar.xz` and the preceding `n172_evidence.tar.xz` to `autoresearch/temp8/dotty_1`. Final archive SHA-256: `64cc86a67f927ec7a07ae3439b6dca6882f1f859ea18be0b0d910ce92d0d8048`.
