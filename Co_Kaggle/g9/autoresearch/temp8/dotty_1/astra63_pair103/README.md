# n103 | Equalize the two opposite support bearings

**One more physical square than either one-sided control; still two short.** Holding the original 65 upright positions, the exact maxima at side ≤10.6742320 within the specified chart are 100, 100, 100 and **101**. The last admits two distinct material witnesses; it is not n102 and has no verified entrant. No fitting run, score offer or upload. These are local results with stated geometry, not a global packing bound.

## Physical test and results

Use only the admitted S13 n103, width 10.679232047361314 on four pinned v20 routes. The two compressed pressure paths meet different opposing walls. The top fan {20,21,22,31} needs a more negative bearing, while the right wedge {87,96} needs a less negative bearing. A preliminary fixed-contact LP suggested that the two local cups could clear together at one common −40.4° angle, respectively −0.766496° and +0.727397° from their previous headings. This is a genuine spin of six hard tiles; no rail moves, corner softness or replacement donors. The mechanism and gate are in scope.json.

Keep the 65 upright seats registered to their original box corners. At width w, a reference tilt center is its S13 center plus (w−L)/2 in both coordinates, and each upright follows its anchored walls. Every remaining tilt can translate independently by ±0.12 in each coordinate, with the specified angles. Every separation face is allowed. Each arm retains the entire upright frame.

| Turned groups | Frame + two local 12-tile cups | Full inherited layout, maximum retained | Missing labels in saved full-frame witness |
|---|---:|---:|---|
| Held at source | 87 | 100 | 11, 23, 87 |
| Upper only | 88 | 100 | 52, 54, 87 |
| Right only | 88 | 100 | 31, 52, 53 |
| Both | 89 | **101** | 52, 54 (or 52, 76) |

Counts are actual unit squares, not projections. The local cups omit 14 additional labels by construction; their gains do not add linearly when those 14 are restored. The four local counts are tight: each held cup has its own necessary deletion U or V, independent of the other, and both updated cups fit intact. All 10 diagnostic CSVs including the isolated six-tile escape below passed exact saved-byte decimal, Python float repr, pandas round-trip and pandas default routes. Largest exact side 10.674231240845947. Polygon and four-axis SAT after serialization give minimum gap ≥1.9999998e−8; the 101 records check 5,050 pairs each. Saved angles unchanged from the arm, registration drift <1e−7 with the working reference W. Source-index maps in trial/receipt.json, separate saved-byte audit in trial/four_route_audit.json.

## What failed and how far the lock can move

At the target width each of these three subassemblies in the coupled arm is impossible with all its own labels present. Frame supports are included below, not silently counted as removable tilt tiles.

| Cut | Inclined tiles | Upright supports |
|---|---|---|
| O | 11,12,23,33,42,52 | 0,13,24,51 |
| B | 12,22,32,41,52,53,64,74,75,85,87,96,98,99 | 13,40,89,95,102 |
| C | 20,31,32,41,42,54,55,65,76,86,87,96,98,99 | 10,30,40,51,89,95,102 |

O and B share 12,13,52, none of which occurs in C. No single omission hits all three, even allowing that omission to be a registered upright. Thus at least two inherited labels must be lost at the target. For the controls the verified list of cuts rules out every pair of tilt omissions while the full frame is kept. For every changed-bearing arm a second proof rules out all 103 at **any width up to and including S13**, not only at the material gate, in the same ±0.12 chart.

Most informative is O: it contains **none** of the changed squares. Merely retuning either pressure group cannot clear O. Even extending its six centers to ±0.1752 still fails at the gate. At ±0.1753 and all 65 registered uprights, the isolated six can clear (71 actual squares, lock_escape_71.csv). In this witness #33 moves left ~0.17530, #42 right ~0.17530. The #12–33 supporting axis changes from 131.468° to 48.741° and #33–42 from 55.507° to −41.259°. Both new faces belong to #33. This narrow bracket is for **O alone**, not for the full assembly; it identifies a local contact change that escapes the cut, not an unrestricted solution.

## Certificate

Proofs include width as a continuous variable. W=10.674231047361314; δ=w−W ranges from −0.674231048 to +0.000000953 in the stage proofs or +0.005001001 in the all-width proofs. These cover [10,gate] and [10,L]; width <10 already has area below 100. At walls a moving tilt center adds δ/2 to clearance. Along a tilt-to-upright signed face u, clearance changes by δ u·(anchor−(1/2,1/2)), using each frame's two wall-registration bits. Both tilts follow the same midpoint so their relative positions do not depend on δ.

For every pair, test both signs of both axes of both squares. Along any such normal the total support is (1+|cos Δθ|+|sin Δθ|)/2. Integer units are 1e−9. Bounds are weakened by 2e−6, enough for rounding, a 5e−7 per-coordinate registered upright error, and negligible heading serialization noise. Variables have closed box bounds. Universally true clauses and impossible alternatives are removed by box support tests. Each LP is a proposal only. The verifier checks a positive exact integer contradiction for each dual leaf with nonnegative multipliers on rows a·x≥b:

    S sum λb > sum_j max(lower_j * (sum λa)_j, upper_j * (sum λa)_j)
    S = 10^9

Leaves retain their used optional rows as premises. A parent disjunction lists a child for **every** viable face, removes the child's corresponding premise and unions the remaining requirements. This permits small reused subproofs with no dependence on irrelevant earlier choices. The root must have no outstanding premises. The resulting 37 proof files (2,183 dual leaves, 6,642 nodes) replay independently of LP success. The verifier also checks deletion-hitting sets across the relevant label windows. Only the conflict cuts constrain the chart; no conclusion is based on optimizer failure.

## Replay

From G9 with the local evaluator available:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
D=autoresearch/temp8/dotty_1/astra63_pair103
M=autoresearch.temp8.dotty_1.astra63_pair103.coupled
python -m "$M" "$D" --verify  # archived integer proof check only
python -m "$M" "$D/replay"
python -m autoresearch.temp8.dotty_1.target318.witness_audit "$D/replay/trial"
python -m "$M" "$D/replay" --verify
```


## Archived evidence

From `Co_Kaggle/g9`, with the pinned Submission 13 bytes at `submission_13.csv`, extract `tar -xJf autoresearch/temp8/dotty_1/check_1213/n103-chevron-pair-evidence.tar.xz -C autoresearch/temp8`. Archive SHA-256 `e802c9fac2c1524607e2202f0a97400323bf71c1600458d7397a4b072d3b2623`.
