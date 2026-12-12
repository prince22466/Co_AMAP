# n146: the two reset triplets reconnect to 144, not 145

**No score offer.** This is the final local follow-up to ../astra63_wing146. It changes the actual bearings of six specified squares. All 24 wing squares can now be present alongside all 109 upright seats at once. But when reconnecting the center, two disjoint obstructions cap this family at **144**. A 144-tile hard witness attains the cap. A 145th label is impossible in this chart, so there is no 145+entrant gate or n146 improvement. No broad fitter, external poses, upload, or board edit.

## The physical change and controls

The prior windows were tied to three tilted squares at each end of a bridge. With width W=12.578781190151872 and normal (−sin t,cos t), the span margin is

    (W−10)sin t + (W−9)cos t −3−sin t−cos t.

It is −0.0070416810 at the source's 39.6507608869°. The nearby lower root is 38.6517105961°. Changing all three bearings to **38.5°** puts the projected margin at +0.0009895931. The two triplets are {18,16,29} and {113,114,128} in the original n146 indexing. This is a material change to both eight-label windows, not a way of relabeling contacts. It is also **inclusion-minimal among the chosen six binary changes**: all seven proper subsets of each triplet fail on that earlier local window, even discarding all other tilted squares and permitting every SAT face. It does not claim optimality over arbitrary angles or labels.

Use the same frame registration as ../astra63_wing146/seats.py: 109 upright seats tied to their walls; the 37 tilt references follow the box midpoint. The controlled family has ±0.25 coordinate domains relative to those tilted references. The 13 central/other labels are {45,47,57,58,59,72,74,85,86,87,99,122,129}. The inner two bridge end-face resets #56–55 and #88–89 are common where those labels are present. A deterministic feasibility LP takes the best nominal nearby face otherwise and has **no width, angle or insertion variable**. Every arm was tested for the full topology first, then checked on actual subsets. The common full fixed-face residual of 0.04176346 is a diagnostic only, never the basis of the no-go. The exact exclusions below permit other separations as well.

| Arm | 109 uprights + wings | 109 uprights + all 13 central + remaining wings | Missing labels in latter |
|---|---:|---:|---|
| Original bearings | 131 | 142 | 18, 128, 56, 88 |
| Upper triplet alone | 132 | 143 | 128, 56, 88 |
| Lower triplet alone | 132 | 143 | 18, 56, 88 |
| Both triplets | **133** | **144** | 56, 88 |

All eight layouts are actual nonoverlapping unit-square endpoints. They are separate feasibility solutions, not a claimed continuous motion or identical centers between stages. The count differences are for these matched witnesses, not a claim that the controls have no better possible subsets. All 13 central labels are present in every center-connected endpoint. The 144 case is trial/paired_with_center_144.csv; original labels in trial/receipt.json. Its worst side across decimal, Python float repr, pandas round trip and pandas default is 12.578781421727497. Vertex SAT minimum ≈2e−8 over 10,296 pairs, enclosed with centered walls, actual maximum shifted tilted coordinate ≈0.208864 and maximum frame shift ≈1.16e−7. None of these partial counts is a claim against the S13 incumbent at that count. The original n146 side remains 12.583782190151872.

## Exact scoped upper bound

Even after the six changes, adding the two central shoulders to the local wing links breaks feasibility. We found two **disjoint sets, including the upright seat dependencies**:

- Upper tilted {31,32,42,43,46,56,65,57,122} and upright seats {19,20,33,41,54,55,69,71,83}.
- Lower tilted {88,100,101,112,114,127,87,74} and upright seats {61,73,75,89,98,142}.

For either set alone, all relevant pairs may select any SAT separating axis, other labels can be absent, and no wall inequality is needed to obtain a contradiction. The upper set contains no switched triplet labels, and the lower contains only #114. We separately certify the lower set both with and without that change. Thus every one of the four arms needs to lose at least one label from **each** set. Even dropping a single upright rather than a wing does not work. The exact upper bound covers inherited labels in this specific positional/angular chart; it is not an impossibility result for a newly placed arbitrary square, free reassignment, a larger move, or a differently chosen angular family.

The proof uses integer arithmetic for all separation disjunctions and branch closures. Per-label normals and reference centers are represented in units of 1e−9. For rounded normals u_i, u_j, half-support along either tile's axis is (1+|dot(u_i,u_j)|+|cross(u_i,u_j)|)/2, rounded down in integer units. All signed axes from both labels are included. Each pair threshold is further **weakened by 0.0002**. This safely allows independent spins up to 0.00004 rad around each nominal bearing plus ±0.00005 per upright-seat coordinate. Indeed, a turned unit square contains the nominal concentric tile of side 1/(cos δ+|sin δ|) ≥ 1−|δ|. The support loss is <0.000049, and projecting a seat shift costs <0.000071. Normal and reference rounding errors across this box are <0.000001. The remaining clearance includes the 1e−6 difference between the working registration and the requested threshold. Center domains are the ±0.25 coordinate boxes around the stored chart; the claim is tied to these boxes, not to an arbitrary new registration.

Within this relaxation the check filters impossible clauses, branches over every surviving direction of required alternatives, and rejects each leaf by an integer nonnegative combination of its inequalities. For inequalities A_j z ≥ b_j and |z_k| ≤ 1/4, the checked strict contradiction is

    4 sum_j (lambda_j b_j) > || sum_j (lambda_j A_j) ||_1 .

The LP supplies candidate weights only. The verifier regenerates the signed clauses, confirms branch coverage and checks integer weights exactly. The upper/new-lower/old-lower trees use 136/98/166 leaves. Including the 14 minimality checks gives 3,833 leaves. audit.py verifies the disjoint dependency sets, actual material labels, hashes, SAT, walls, geometry domain and the four-route receipts. No presolve status or failed fit counts as a certificate.

## Reproduce

From G9 with a single CPU thread, D points to this packet. To preserve the archived runs, copy the packet and use the corresponding module name and path for a fresh run.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
D=autoresearch/temp8/dotty_1/astra63_reseat146
M=autoresearch.temp8.dotty_1.astra63_reseat146
python -m "$M.physical" "$D/trial"
python -m autoresearch.temp8.dotty_1.target318.witness_audit "$D/trial"
python -m "$M.certificate" "$D/cuts"
python -m "$M.certificate" "$D/cuts" --verify
python -m "$M.audit"
```

The last two commands replay the existing signed trees and audit without optimization. Exclusions use the n146 chart and local SAT test, not the independent n56 1.14-wall lemma. The prior 133-label obstruction is cleared; what now has to change is the inner shoulder on both sides.


## Archived evidence

From `Co_Kaggle/g9`, with the pinned Submission 13 bytes at `submission_13.csv`, extract `tar -xJf autoresearch/temp8/dotty_1/check_1113/n146-reseat-evidence.tar.xz -C autoresearch/temp8`. Archive SHA-256 `09b5babc853cb11a1883334cc732f89390e1114acce448e6aaa8f2cd3b059383`. For the notch replay also extract `check_1043/n146-slats-wings-evidence.tar.xz` into the same Temp 8 directory.
