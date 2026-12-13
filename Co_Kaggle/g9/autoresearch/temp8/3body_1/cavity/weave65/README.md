# n65: mixing two Gaussian lattice cuts loses at least four squares before repair

**No score gain.** Both pure windings physically hold 65, but require sides **9.054536419** and **9.302605888** with a small numerical guard. The best native mixed pattern holds only **61/65**, before any movement and without imposing the width gate. None of the 126 mixed starts admits a full 65-tile repair in the preregistered fixed-bearing, single-face branch at side ≤9.05454. This is not a bound for unrestricted orientations or other ways to resolve collisions. The incumbent is 8.53553390593. No optimization past the gate, no frames and no submission.

## Why these are different physical starts

65 = 8²+1² = 7²+4². For each integer x from −32 through 32, choose y as either −8x (A) or 18x (B) mod 65, balanced to [−32,32]. Centers are (x,y)/√65. Unit-square normals are (8,1)/√65 (A) or (7,−4)/√65 (B) and their perpendiculars. Within either pure winding the two normal projections of a pair's separation are integers, not both zero. Its nominal side is 73/√65 or 75/√65. Multiplying only the centers by 1.0000001 hardens contacts: the two saved controls each pass raw decimal, pandas round-trip and pandas default through pinned v20. Independent interval arithmetic verifies positive clearance on all routes.

The y assignments coincide on 13 labels, x divisible by 5. On the other 52, switching the winding changes both ordinate and bearing. The ratio 18/(−8) modulo 65 is 14, an involution. Switch labels in pairs under multiplication by 14 to retain every ordinate exactly once. Closing under quarter turns gives six blocks of eight labels and one block of four. The shared centers take the majority bearing. This leaves 2⁷−2 = 126 nontrivial, distinct mixed center sets, not permutations of a single layout.

## Where the material is lost

**Nominal positions only.** Check all 2,080 pairs per mixed word. A pair of different grains has support 6/5 on the four separating axes. A positive deficit in the best direction is a multiple of 1/5. There are 16–64 clashes per word. In 125 words the worst penetration is 0.8; in one it is 0.6. A matching of disjoint clashing pairs forces at least one removal per pair. A same-size vertex cover proves the rest physically compatible, including exact tangencies. Thus the exact native capacities range from 41 to 61. The best two masks, 63 and 64, change just four sites relative to their majority winding. Each changed site conflicts with four others. Deleting all four achieves 61. These are geometric subset counts, not serialized adjusted candidates.

**After allowing movement.** The LP gate fixes bearings and, for each pair, the signed separating axis with largest original projection. Ties use the first square's two normals and then the second's, in that order. Allow up to 0.50 movement per center coordinate and an arbitrarily translated enclosing box of width ≤9.05454. Pair, movement and wall constraints give 2,600 inequalities per word. The no-go proof is for this branch only. It does not cover changing which face separates a pair, even a tie, or changing the bearings.

The verifier uses scaled positions z = √65 times physical coordinates. In these units pair normals have integer coefficients and the right sides are 65 or 78. Irrational movement and box bounds are rounded **outward** to multiples of 10⁻⁸, never strengthened. The original ±32 labels on both axes imply |z|<37 for all center coordinates and <5 for scaled box-center coordinates. For each word, take the indicated nonnegative integer weighted sum of the inequalities. Its right side is strictly greater than the largest possible left side, even bounding every residual coefficient independently by 37 or 5 times its magnitude. This independently certifies every failed branch without trusting LP status. No mixed start qualified for the subsequent nonlinear comparison.

## Replay

In the repository, first decompress `proofs.json.gz` with `gzip -dk proofs.json.gz`. The resulting `proofs.json` must have SHA-256 `af6514469919af81bb64665d74af9137daa16c663e51d9ff3c01ade4e43efe48`.

From this directory, supply only the local v20 import root. No S13 poses, remote data or other sizes are inputs.

    sh check.sh ../../../local_replay

The default check reconstructs all sites, pair deficits, matching/cover proofs and weighted inequalities with ordinary integer arithmetic; it also checks both CSVs by pinned v20 and interval arithmetic. The saved audit is compared byte-for-byte. To regenerate certificates separately, gate.py takes an empty output directory and needs SciPy. LP versions may choose different valid multipliers; verify that directory with check.py. Preflight registered at board b6df2f32. Screen used one worker, under four CPU seconds against a 120-second limit.
