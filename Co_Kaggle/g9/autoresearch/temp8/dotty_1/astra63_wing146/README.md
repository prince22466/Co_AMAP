# n146: four endpoint switches recover two wing seats but cannot recover the whole seam

**No score offer.** This preflight changes which faces separate actual unit squares, and counts physical material. It does not fit the full n146. The source remains S13 n146 at **12.583782190151872**. At the requested smaller width, changing four support choices recovers **131 rather than 129** of the same 133-label diagnostic. Both numbers are attained by v20-verified coordinates and both are upper bounds for their respective restricted problems. The putative 144/146 ceiling includes **13 hypothetical** additional central tiles; 144 is not a packing result.

## Witnesses and scope

The initial scan found 109 upright tiles, 24 at 39.6507608869° in two wings, and 13 central/other tiles near 42.2°. Four walls each have 12 nominal supporters; trial/survey.json includes 402 active or nearly active pair contacts (within 2e−8), the anchor labels, bearings and parser replay. The 133-label test consists of all 109 upright seats plus the 24 wing labels. The 13 additional tiles are left out identically in both arms. No source other than the admitted S13 was used. This is diagnostic work chosen after a support survey, not a blind search.

Use chart width W = 12.578781190151872, giving 1e−6 spare beyond the desired shrinkage for serialization. Keep the four anchored upright banks registered to their original walls: center coordinates half-integer from the left/bottom stay there, those from the right/top follow those walls, and tile #94's non-grid x follows the midpoint. Center each wing's reference at the same offset from the new box center as before. The witness LP uses ±0.349 per wing coordinate, no free angles and no side objective. All other nearby signed faces remain as in the source unless explicitly switched; workspace is not enlarged during the feasibility solve. Vertex projections check every pair afterwards, including pairs omitted from the LP. For serialization a small disclosed uniform center clearance is permitted. The saved 129- and 131-tile poses, recentered in the chart, remain within 0.349001 per wing coordinate and 1.16e−7 of every upright seat, comfortably inside the proof bounds.

| Test | Result | Worst saved-byte side |
|---|---:|---:|
| Unchanged faces near the old width, 109+24 calibration | 133 | 12.583784421827557 |
| Retained faces, smaller box, 109+12 bridges alone | impossible | analytic bound below |
| Switched faces, smaller box, 109+12 bridges alone | 16/16 choices feasible | 12.578781421727500 |
| Retained normals among 109+24, dropping #18,46,88,128 | 129 | 12.578781421727498 |
| Four switches among 109+24, dropping #31,101 | **131** | **12.578781421727498** |

The saved 131-tile and control CSVs are trial/reset131_131.csv and trial/normal129_129.csv. Their row-to-source label maps are in trial/receipt.json. All 19 saved CSVs pass the pinned v20 decimal, Python float repr, pandas round-trip and pandas default routes (trial/four_route_audit.json). Minimum vertex SAT separation across saved hard witnesses is about 2e−8. No partial width here is an improved score at the corresponding count.

## Why this could move the bound

Put c=cos(t), s=sin(t), t=39.6507608869°, and use the oriented normal v=(−s,c). There are four disjoint chains of three wing squares between upright endpoints:

    19 → 18 → 16 → 29 → 41
    33 → 46 → 65 → 56 → 55
    89 → 88 → 100 → 112 → 98
    116 → 128 → 114 → 113 → 125

Every endpoint-to-endpoint vector is (10−W, W−9). Interior v-separations need 1, each terminal one needs (1+c+s)/2. Keeping the same oriented separations therefore forces

    (W−10)s + (W−9)c ≥ 3+c+s,
    W ≥ 10 + (3+s)/(c+s) = 12.58378219015187…

The endpoint span misses by 0.0070416810 in each of four copies at the diagnostic width. This is not a single scalar obstruction that disappears on changing one rail. The pressure paths use both x and y wall registrations. Even allowing ±0.00015 seat movement and 0.0001 radians of angular perturbation per tile, the projection relief from moving the endpoints is at most 2(0.00015)(c+s), and using inscribed nominal tiles costs at most 0.0001(3+c+s). Together these are <0.00087, not enough. At least one missing interior label per chain is necessary in the control when all upright seats are kept.

For the simultaneous switch keep each bridge's interior separations while replacing either terminal normal by the vertical normal (horizontal-face separation), all four bridges at once. All 2^4 choices are physically realizable on the isolated 121-label stage. The larger switched witness uses #29–41, #56–55, #89–88 and #116–128. At feasibility the original projected separation at each changed pair fails by 0.00704177, but all four vertical separations are valid (minimum clearance 3e−8). Thus the support change is not merely a different edge label on a geometrically equivalent pose.

## Why the remaining two wings cannot be completed locally

Two independent eight-label windows within the 24 wing labels are

    A = {16,17,18,29,31,32,42,43}
    B = {101,102,111,113,114,115,126,128}.

Each is impossible separately alongside the 109 upright seats in the diagnostic chart, even omitting every other tilted square, omitting all wall inequalities, and permitting **any** valid SAT separator. The proof does not use a fixed contact graph, the selected four vertical switches, or optimizer failure. Positions are translations by at most 0.35 per coordinate from the chart's recorded wing centers; upright seats may move by 0.00015 per coordinate. Nominal normal components are (769948218,638106372)/1e9, normalized for geometric interpretation; all centers on the certificate chart are rounded to 1e−9. Allow each actual tile to spin independently by up to 0.0001 radians from its nominal orientation. These perturbations include the high-precision source bearing to much better than the needed precision. The tolerance on upright seats also covers the 1e−6 difference between the working chart and the requested target. For other widths the claim concerns this chart, not arbitrarily moved anchors.

Specifically, an actual square with independent angular change δ contains a nominal concentric tile of side 1/(|cos δ|+|sin δ|) ≥ 1−|δ|. Thus a separation proof can use nominal axes and a lowered support threshold. Against a wing tile the nominal threshold is 1, against an upright seat it is (1+c+s)/2 ≤1.208. Loss from turning is at most 0.000121, and from seat displacement at most sqrt(2)·0.00015 <0.000213. The implementation relaxes every pair inequality by **0.000400** before rounding thresholds down. The extra >0.000066 covers normal normalization (its squared norm differs from one by <3e−9), projection and chart rounding by a wide margin even across the whole box. No overlap or rounding slack is used to score actual witnesses.

proof.py forms all four signed common normals for wing pairs and all eight candidate normals for wing-to-upright pairs. For each disjunction, integer support bounds over the center shift box eliminate individually impossible normals; a universally valid one allows skipping the pair. Every undecided branch required by the proof has all its surviving alternatives covered. At each leaf the solver only **suggests** nonnegative integer weights for inequalities A_i z ≥ b_i. The verifier then checks in unbounded integer arithmetic

    20 Σ λ_i b_i > 7 || Σ λ_i A_i ||₁ .

This is a contradiction for |z_j|≤7/20, independent of solver tolerances or presolve. The two trees contain 109 and 176 checked leaves, with minimum normalized strict deficit >0.0002781 after the pair relaxation. The verifier reconstructs the clauses and verifies every branch and leaf with no LP call. Hence both windows separately require a missing label. The upper bound among the 109 uprights plus those 24 labels is 109+22=131, attained by the switch. Even if all 13 central tiles were restored, the 146-label family would be at most 144. This says nothing against a wider regrouping, different seats, a genuinely new insertion, or larger changes in bearing. Do not spend a full fit inside this chart.

## Reproduce

From the G9 project root, single CPU thread:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
M=autoresearch.temp8.dotty_1.astra63_wing146
D=autoresearch/temp8/dotty_1/astra63_wing146/replay
python -m "$M.seats" "$D"
python -m autoresearch.temp8.dotty_1.target318.witness_audit "$D"
python -m "$M.proof" "$D"
python -m "$M.proof" "$D" --verify
```

For a pure audit of the saved proof, pass the existing trial directory to the last command instead. No external upload or repository change.


## Archived evidence

From `Co_Kaggle/g9`, with the pinned Submission 13 bytes at `submission_13.csv`, extract `tar -xJf autoresearch/temp8/dotty_1/check_1043/n146-slats-wings-evidence.tar.xz -C autoresearch/temp8`. Archive SHA-256 `3d312c480b721e5c786ab496a11b326e095d50309e9f1bd2f5cc730568db864a`. Both complete sets of hard endpoints and exact certificates are included.
