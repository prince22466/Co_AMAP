# n103: transferring both support gaps loses two cap squares

**No score offer.** The top and right wall runs can accommodate only a fraction of a one-slot re-indexing before both mixed-angle end caps cannot coexist with the new upright seats. The full paired re-index has a local ceiling of **101 inherited labels out of 103**, even allowing every separating face. No n102+entrant gate or n103 improvement, hence no broad fit. This is a local bound, not a result about arbitrary n103 packings.

## Actual geometry and matching controls

Starting with S13 n103 (10.679232047361314 on four pinned v20 routes), use W=10.674231047361314, slightly inside the requested threshold. The 65 uprights are registered to their original walls. The 38 tilted reference centers follow the box midpoint. There is a gap T=W−10=0.674231047361314 in a ten-seat top run between #0/2. Its right-column counterpart is between #101/89. At each gap move the adjacent upright seat across the opening, horizontally at the top and vertically on the right. At distance T the opening is one position away. The original seats do not simply receive new labels. This changes boundary support registrations on two perpendicular walls, not interior bearing pivots or shape softening.

At the top the eight selected tilted labels are {11,12,21,20,31,33,23,32}; on the right the six are {99,78,97,88,87,96}. These two small obstruction sets were selected from a preliminary feasibility survey. Every such square can translate independently by ±0.35 per coordinate, at its own source bearing. Both endpoints of each notch are tested as alternative owners. Controls are no transfer and only one of the two perpendicular transfers.

| Seat travel | Simultaneously attained with the other cap present | No all-label placement at or above, through T |
|---|---:|---:|
| top #2 left | 0.2734024 | 0.2737 |
| top #0 right | 0.4065756 | 0.4069 |
| right #89 down | 0.2488241 | 0.2499 |
| right #101 up | 0.0578590 | 0.0584 |

These are feasibility brackets in the chart, not trajectories. The largest attained top and right values are compatible in the **same** hard layout (trial/travelling_plus_minus_79.csv). Their upper bounds are only about 60.4% and 37.1% of the needed travel. All four simultaneous partial transfer pairings, plus the unchanged control, retain 79 physically present squares. The four single complete transfers retain 78 after removing #11 or #99 as applicable. All four paired complete transfers retain 77 after removing both. The 24 other tilted labels are not included in these counts; adding all 24 hypothetically gives at most 101 under the complete paired transfer. **101 is not a packing result.** The 79/78/77 cap counts are tight in the given family.

All 13 physical CSVs pass all pairs and wall checks, then pinned v20 decimal, Python float repr, pandas round-trip and pandas default routes on saved bytes. The worst exact side is 10.674231240845947; the smallest pair separation is about 2e−8. The original label maps and independent hard geometry checks are in trial/receipt.json. Alignment for serialization keeps the upright centers within 5e−7 of their prescribed seats and all selected tilt centers within the chart. No score was inferred from a partial witness, travel distance, or solver status.

## Why losing the gap matters

After a full transfer the old opening is covered by a continuous run of upright material one unit deep. At unchanged angles the outward-most vertex of #11 remains over that run for every allowed tangential displacement: the initial x is about 2.335, the vertex offset is at most 0.044 and the tangential radius is 0.35. For #99 the corresponding y is about 2.364, offset <0.062. In either direction the common covered run extends at least from T+1 to 3, so those vertices cannot pass the support. For folded angle t, the center therefore needs depth at least 1+(cos t+sin t)/2. Subtracting the actual depths gives required inward movements **0.339539** and **0.316274**. At a smaller radius of 0.30 this alone would force the tip bearings down to 25.42° and 31.71° or less: for the excluded larger folds the support vertices remain over the run. At the tested 0.35 both tip movements alone are possible. The reason for rejection is the **joint** cap constraints, tested below.

## Continuous exclusion certificate

Each tree covers a whole interval of travel, not individual samples. Every tilted center has two translation variables in [−0.35,0.35], plus one shared moving-seat travel variable in [the stated exclusion start, ceil(T·1e9)/1e9]. Caps remain inside the four walls. For each tilted pair or tilted-to-frame pair use all distinct signed normals from both unit squares. With unit direction vectors u and v, the separation threshold along either square's axis is (1+|dot(u,v)|+|cross(u,v)|)/2. At a wall the threshold is half the sum of absolute bearing components. Seats not moved in this cap stay fixed; the other cap's moving seat is too far to feature in any nontrivial clause.

Constants use integer units of 1e−9; thresholds are rounded down and weakened by 2e−6. This is conservative for normal/component rounding across the box (<1e−7), a possible registered upright center error ≤5e−7 per coordinate, and the difference between W and the gate at the far walls. The proof concerns the stated fixed-bearing reference chart, not arbitrary frame slides, reassignments or angle changes.

The verifier uses the integer support of each affine alternative over the complete translation-and-travel box. It removes alternatives that cannot hold, drops universally satisfied clauses, and covers every surviving direction at each required branch. At a leaf the solver has supplied nonnegative integer weights for asserted inequalities A_j z ≥ b_j. The verifier checks the strict contradiction

    sum_j lambda_j b_j > sum_i max(L_i c_i, U_i c_i),
    c = sum_j lambda_j A_j,    z_i in [L_i,U_i].

All quantities in this check are integers after common scaling. The four trees have 6,369, 6,269, 256 and 204 leaves, respectively (13,098 total); no fit or LP status is accepted as proof. Nontrivial support labels for the top are {0,2,10,11,12,13,14,20,21,23,24,30,31,32,33,34}; for the right {69,78,87,88,89,95,96,97,99,101,102}. They are disjoint, including the frame labels. The resulting two mandatory losses cannot be absorbed by omitting one boundary seat. The certificate is silent about unregistered seat layouts and freely turned caps.

## Replay

From the G9 project root:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
D=autoresearch/temp8/dotty_1/astra63_rail103
M=autoresearch.temp8.dotty_1.astra63_rail103.phase
python -m "$M" "$D/replay"
python -m autoresearch.temp8.dotty_1.target318.witness_audit "$D/replay/trial"
python -m "$M" "$D/replay" --verify
```

For integer-only verification of the archived proof use the final command with "$D" instead of "$D/replay". Inputs are the admitted S13 n103 rows, hashed source and local evaluator; no external geometry.


## Archived evidence

From `Co_Kaggle/g9`, with the pinned Submission 13 bytes at `submission_13.csv`, extract `tar -xJf autoresearch/temp8/dotty_1/check_1143/n103-fold-rail-evidence.tar.xz -C autoresearch/temp8`. Archive SHA-256 `d88b9a11948c82c25b9cda6ea3a19f50dcb01ff125b6a05458e6429ffb0033db`. Full physical endpoints and proof trees included.
