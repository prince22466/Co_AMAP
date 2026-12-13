# Polyform recut correspondence: real fixture passes; no transferable S13 match

The [protected polyform](../ultra_polyform/README.md) is a 4×4 pocket with five unchanged posts, two old nonconvex modules holding 9 units, and a 20-unit untouched outer collar. Simultaneously recutting both modules leaves all 25 protected tiles and adds a net true unit. The scanner independently rediscovers the synthetic **34→35** preflight at the same measured side **6.0000015**, verifies both fixture counts and compares the 25 protected rows literally. It also recovers a reflected copy at arbitrary bearing .3799 rad and non-grid phase .25912143 without being told the pose. Both newly built 35 outputs pass all four saved-byte parser paths. In contrast, the fully occupied 6×6 test exhibits near-endpoint grid correspondences but no real fractional match. These controls are not released scores.

## Static scan and actual physical obstacle

- Byte-pinned S13 and exact local side receipt only. **474** eligible source counts, **278,364** poses, excluding the listed parked destination sizes and active scopes. Require prospectively smaller exact source side than the destination baseline, even if it is an intentional grid fallback. No coordinate imports.
- **3,832,926** anchored hypotheses include all four quarter turns and both reflections for each measured bearing, plus guarded frames inferred from the actual two fixed post centers. An exact common-bearing pose is represented by its original post bearing and center; near-match ranks are measured anchored diagnostics, not a global rigid-registration optimum. Identify the eight constant upper tiles and all twenty collar tiles first, then the six shifted positions (one unchanged post and five old seats).
- The six shifted roles share one continuous phase, not six unrelated snaps: each valid assignment's horizontal minimax solution is the clipped midpoint of its extreme measured offsets. Enumerate these assignments (up to two source centers per narrow seat), then audit the actual unchanged rows. Broad center/bearing identification tolerance is .105 units/.045 rad; the literal numerical-match guard is **2e-7** for each, pitch in [1−1e-8,1+2e-6]. The primary robust phase interval is [.025,.975], and a separate measured check requires the actual post to be farther than .008 from the phase endpoints. No optimizer changes any pose.
- **244** near-zero numerical hypotheses across 9 distinct sources, all graded one by one. Their measured phase is within **1.763e-7** of an endpoint, consistent with ordinary grid numerical drift, not the synthetic transfer. **Every actual recut hits a retained square.** Best static SAT separation is still **−.9999998105**; no S13 hypothesis reached a valid static candidate for a parser test. Nothing was accepted, fitted or reserved. The raw counts include alternative frames around the same physical patch.
- The closest measured fractional footprint under the robust phase rule is **n505→506**, center-component mismatch **.0125095657**, but a new seat and an unchanged tile penetrate **.9875095657** in true SAT. Its nominal benefit if it were possible is **.0008828599** points. Among the strict numeric-but-blocked group, the largest nominal destination gain was **n340→341, .0013735151**; among all eligible sources, direct hypothetical **n38→39** ranks highest at **.0165917270**. These point figures use exact frozen source and destination sides; none became a geometric gain.
- Across **46,096** measured fractional-near hypotheses, the best *least blocked* candidate is **n209→210**, with an actual retained center just **.1434003725** from a new center. Two true unit squares each contain a radius-.5 disk, so keeping the exterior fixed requires one of the proposed new centers to move at least **.8565996275**, regardless of bearing. Even allowing both tiles to move means at least one must move .4283. No scanned fractional hypothesis survives even a .05 one-sided motion bound. This is a geometric lower bound on relaxing these measured proposals, not a global impossibility for a differently constructed protected pocket.

**Decision:** no caller-supplied approximate motif warrants a small-motion fit. Missing space, not narrow angle error or loss of fractional-phase resolution, is the blocker for these hypotheses. Releasing the colliding exterior square would change this intervention. That alternative has not been tested or reserved.

## Replay

From the G9 project root:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
M=autoresearch.temp8.dotty_1.polyform_correspondence
S=autoresearch/temp8/dotty_1/run_1813/baseline/submission_details.csv
P=autoresearch/temp8/dotty_1/ultra_polyform
D=polyform_correspondence_replay
python -Wignore -m "$M.scan" submission_13.csv "$S" "$P" "$D"
python -Wignore -m autoresearch.temp8.dotty_1.target318.witness_audit "$D"
python -Wignore -m "$M.compact" "$D"
```

Measured 43.4 s, at most two workers. Full receipt `fb379a09edea0f57fddcce9629c145e9977ac52737b4bd340442c9954b36fe0d`; saved-byte four-route control audit `226933bb02e62e4dc40a5d4dda7411bdda0e10379622f1b4334c0c18322eba15`. Archive contains only the two exact rebuilt synthetic controls and diagnostics; no S14 or user-facing score change.

Unpack `transfer-evidence.tar.gz` into `autoresearch/temp8` for full diagnostic reports and exact controls. The input fixture and numeric side table are in the earlier archives.
