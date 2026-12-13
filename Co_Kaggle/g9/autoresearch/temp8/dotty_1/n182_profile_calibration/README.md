# Sealed n182 strip-profile calibration

**Failed at the declared physical gate; no fitter or score claim.** The generation reads original S13 poses only for n182, whose exact width is about 13.97091644. It uses only an already-known n156 side scalar. The goal was to recover n156 at/below 12.977053 or at least an actual retained n154/n155 with a literal extra compatible tile at that wall. Internal geometry used 12.977050 to reserve room for Decimal/float transport. No external poses, n156 coordinates, new target reservation, or optimization over physical poses.

The rank-stair treatment uses nine knots along each seam, fed only by density of complete source squares. A deterministic dynamic program chooses nearby knot offsets and bounds neighboring offsets, then interpolation gives a continuous tangential profile. Normal shrink is a monotone C1 taper; all n182 pose labels are mapped before the decision to retain any. The straight ramp control uses exactly the same normal shrink function and widths but no tangential profile. The sharp step and uniform whole-box scaling are separate controls. For each of 449 center maps, true square SAT determines the conflict graph. Component-free greedy selection, fixed small graph-only MILPs, and disjoint robust-conflict matchings compare physical subsets without moving any more centers. Conflict status uncertainty never became proof of legality.

| Arm | Center maps | Best four-route exact retained |
| --- | ---: | ---: |
| Adaptive rank profile | 192 | 121 |
| Straight identical ramp | 192 | 121 |
| Sharp straight strip | 64 | 135 |
| Global linear center scaling | 1 | 57 (58 with one extra tile) |

The strongest three arms fail even the literal entrant sweep. The adaptive arm is 33 squares short of the ≥154 precursor base, and 35 short of the exact 156 recovery. The preceding owned n182 exact strip excision had already returned n140 slightly below this side, so this extra compression step regresses. The fixed-map robust matching ceiling reaches 156, so the count gap is a measured method failure, not a proof of impossibility of n156 or even of all maximum independent sets in this finite bank.

Replay from `Co_Kaggle/g9`:
```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
D=/tmp/n182-profile-replay
python -m autoresearch.temp8.dotty_1.n182_profile_calibration.profile submission_13.csv "$D"
python -m autoresearch.temp8.dotty_1.target318.witness_audit "$D"
diff -qr autoresearch/temp8/dotty_1/n182_profile_calibration/final "$D"
```

## Archived evidence

From `Co_Kaggle/g9`, with the pinned Submission 13 bytes at `submission_13.csv`, extract `tar -xJf autoresearch/temp8/dotty_1/check_0743/strip-profile-evidence.tar.xz -C autoresearch/temp8`. Archive SHA-256 `dfcf50bcb317954fe6edf25cd62b0896d08cb4b82577dbba6c4f152a3617df26`.
