# n172: six transverse locks open; the longitudinal seam stays too narrow

**Matched physical count 166 → 171. At the gate the largest additional square in this family has side at least 0.96961 and strictly less than 0.97000.** This does not qualify as a 172-packing, nor does the 171 witness beat S13 n171. No fit escalation, score offer or upload. These conclusions concern the specified sector change, not arbitrary 172 layouts.

## What was selected

Only the admitted S13 n172 poses were read. Four local v20 routes give side 13.614689853283598. Working W = 13.609688853283598; gate = 13.60968985328. The incumbent has 49 diagonal tiles, of which 40 share the two opposed bearings ±44.217583°. The remaining 123 seats include seven very slightly tilted squares, not forcibly snapped upright.

The selector in entry.py traces complete parallel-contact paths from one side of the diagonal band to the other. Six have exactly three diagonal squares between two upright seats:

    44 →   2 →  5 →   8 →  61
    60 →   7 → 11 →  15 → 111
    120 → 16 → 19 →  23 → 132
    123 → 22 → 26 →  30 → 118
    73 →  31 → 35 →  38 → 143
    153 → 40 → 41 → 106 → 119

They have no label in common, even counting the terminal seats. In the first two, the endpoint difference has southeast components w−10 and w−11; the last four exchange components. Therefore the width clearance for their parallel faces is the same function of folded bearing b:

    clearance = (w−11) cos b + (w−12) sin b − 3

At W this gives −0.00707182 at the old bearing. The nearest zero is 43.59422633°. A single choice of 43.56° leaves +0.00037801. Instead of bending individual tips or re-indexing boundary seats, the two entire carriers counter-rotate toward ±43.56°, so each transverse chain gains space without alternating angular defects along the band. This prescription and its control were recorded in scope.json.

The new issue is longitudinal. The chain 45 → 1 → 5 → 9 → 15 pushes along the other faces into #14. Its rightward motion is blocked by #18. A separate four-leaf certificate proves #14 must move up **more than 0.0214** within this chart, even allowing the alternative supports at 14 and 15. The changed witness moves #14 right by 0.000824 and up 0.037876. A one-face linear screen over all 49 possible missing diagonal labels selected only #108 for a single deletion. That screen ranks the mechanism; the final rejection uses **all** separating faces, not a held contact graph.

## Actual counts and width

Each eligible tilt and #14 can translate ±0.04 per coordinate independently, retaining the specified bearings. Width changes shift reference tilt centers with the box midpoint; the 123 near-upright references follow their wall-registration bits (a fractional coordinate more than 0.24 from 0.5 follows the far wall). The other 122 seats are retained at those references. Square #14 keeps its 0.002397° tilt.

| Arm | Hard units present | Omitted labels | Worst saved-byte side |
|---|---:|---|---:|
| Original bearings, same allowed movement | 166 | 2,15,19,26,35,41 | 13.6096891054773775 |
| Counter-rotated carriers, #14 free to slide | 171 | 108 | 13.609689105477378 |

Both CSVs pass all four pinned v20 routes, including pandas default and round-trip. Independent polygon SAT checks cover 13,695 and 14,535 pairs respectively, minimum separation ≥1.9999998e−8; all walls checked. The six disjoint paths certify the control's 166 ceiling at the working registration and gate, including every separating axis and permitted translation. The changed count of 171 is tight for this chart because even an unrestricted 172nd pose cannot complete it. No result here claims improvement over the stored n171 incumbent.

## Entrant, not a vacancy proxy

The 171 saved hard squares accommodate a **diagnostic gauge** of side 0.96961, at (4.08565183, 5.28735352) measured from the box minimum and bearing 43.56°. It is not in the CSV and is never counted as a unit. Projecting its actual corners against every saved unit gives minimum clearance 3.29e−6. The six nearest supporting tiles are 11, 14, 10, 15, 20 and 17. The next closest has a gap >0.2249. These six describe the reported local contact pattern, not a proof that they suffice by themselves to block every entrant.

For the upper bound let all other 48 diagonal tiles and #14 move simultaneously in their allowed boxes; do not freeze the saved 171 arrangement. The entrant has **no** position or angle restriction.

1. For a square of side ≥0.97, the center must be at least 0.985 from every retained unit center by the inscribed disks. An integer rectangle recursion over the whole container excludes 489 boxes, allowing the full center uncertainty of all retained tiles. The six remaining boxes are inside [3.9,4.45] × [4.8,5.5]. The depth is 16. The same cover applies through the source width.
2. Each angular interval of half-width r radians around m has a common lower test: a square at any angle in the interval contains a concentric square at m of side s/(cos r + sin r) or larger. Take the smaller conservative s/(1+r), using π<355/113 and rounding down. An impossibility proof for that smaller test square excludes side s on the whole interval. The 33 terminal intervals cover [0°,90°] for s=0.970 at the gate. Another 11 cover a full unit through the original width. This is continuous angular coverage, not an angle-grid comparison.
3. For each contained test, require all SAT alternatives for square pairs and all wall conditions. At a signed normal of the first square the necessary gap is (s1 + s2 (|cos Δ|+|sin Δ|))/2; the other square's normal interchanges the lengths. Width is a shared continuous variable w−W in [0,0.0000011] for the stage and [0,0.005001001] for the source-width test. Thus these statements include the working registration, the material gate, and for full-unit exclusion every intermediate width through S13. Smaller actual spans inside the tested boxes are covered; wall registrations outside those intervals are not claimed.
4. Normals and references use an integer scale S=10^9, with thresholds weakened by 3e−6 for rounding and sub-micro seat drift. At a dual leaf the verifier checks strict integer contradiction for selected rows a·x≥b and nonnegative integer multipliers λ:

       S sum λb > sum_j max(lower_j * (sum λa)_j, upper_j * (sum λa)_j)

   Face choices are resolved by checking a subproof for every surviving face, removing that branch's own row from its needed premises and taking their union. The root must have no outstanding premises. LPs only propose weights and branch order. The archived proof uses 8 leaves for the six chains, 4 for the shim, 880 for the stage aperture, and 127 for the full unit through S13: **1,019** replayed integer leaves.

## Replay

To restore the checked witnesses and proof, run from G9:

```bash
D=autoresearch/temp8/dotty_1
tar -xJf "$D/n172_evidence.tar.xz" -C "$D"
```

Archive SHA-256: `3c60cdaf85c6682b9a612fda76556986b119251134a6c263e5c51b631fb272a0`.

From G9 with the local evaluator:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
D=autoresearch/temp8/dotty_1/astra63_sector172
M=autoresearch.temp8.dotty_1.astra63_sector172.entry
python -m "$M" "$D" --verify  # archived proof, no linear optimization
python -m "$M" "$D/replay"
python -m autoresearch.temp8.dotty_1.target318.witness_audit "$D/replay/trial"
python -m "$M" "$D/replay" --verify
```

See trial/receipt.json for source and output widths, hard geometry, ranked vacancy candidates, gauge and label correspondence; trial/four_route_audit.json for independent saved-byte validation; proof/summary.json for exact proof metadata, center cover counts and angle intervals.

