# n212: paying multiple returns against one shared motion

**Calibration, not an offer.** The bounded sister search produced no complete seven-return profile for a genuine 205-seat host. No attempt to fill missing leaves, no global refit, no proof against all six departures. This packet establishes a deterministic payment check and a false positive of both disk clearance and independent arm tests.

From Co_Kaggle/g9 run `python -B -m autoresearch.temp8.dotty_1.astra63_hallpay212.run`. Reference run 1.94 CPU s, 110180 KiB peak RSS, one worker, no randomness. SHA-256 of receipt.json: `6b82c1335c2aa93a9ff32dfe147c7511cacf7de6f074c7d087af0033a7c5949a`. Geometry input only S13 n211, pinned in run.py with the scoring files and fixed-point trigonometric helper.

## Calibration with an occupied center

Center the donor at (7.5,7.5) by its vertex bounding box. W=14.999. The 205-seat host omits the two three-member columns (120,121,122) and (127,128,129). The two columns flank the retained #124–126 train, not a crop. For the planted test only, first withhold #117 to make a source of 210; now omitting those six leaves 204, so returning seven amounts to **211**, not 212. In the order of the two columns followed by #117, translate the left column and #117 by δL e, the right by δR e, with e the first body axis of #124. The two nonzero choices are ±.002. All seven returns have pairwise SAT clearance before testing the host.

| Profile | Held + requested | Common disk test | Common square payment | Verified width, max parse |
| --- | ---: | --- | --- | ---: |
| Six restored in place | 205+6 | pass | paid, 0 moved | 14.993552425010 |
| Planted +,+ | 204+7 | pass | paid, 28 moved | 14.995770612304 |
| Planted −,− | 204+7 | pass | paid, 59 moved | 14.996070251844 |
| Planted +,− | 204+7 | pass | impossible at #124 | — |
| No withholding, +,+ | 205+7 | fail | stranded at retained #117 | — |

Moved means pre-padding center changes over 10⁻⁷ in either coordinate. Tabulated widths are rounded up. Both coherent shifts initially overlap retained squares at 14 and 11 pairs respectively: neither positive is recovered by leaving all neighbors fixed. Under inward shifts (+,−), the disk solution changes no center materially but leaves 13 true square conflicts. All left-hand entrants are simultaneously legal against one shared retained motion (the +,+ control), and all right-hand entrants against another (−,−). The nominal unpadded return coordinates agree exactly between the corresponding columns and the failed join. Taking their union is illegal; #120 and #127 alone give #124 mutually inconsistent demands.

## Algorithm and limits

`admit(IH,R,tag,focus=None)` takes the retained donor indices and six or seven **concrete** return poses (x,y,angle in radians). Check all returns against one another and the walls first. One LP per arm has the same variables, 2400 dual-simplex iteration budget, proximity list, and sum of absolute coordinate motions objective. Each retained role has one shared (dx,dy), bounded by ±.00999, used against all its returned and retained neighbors. Bearings stay nominal in the constructive LP. Disk control: impose projection ≥1 on the normalized current center difference. Square treatment: pick the most separated of the four current face normals, signed toward the first center, and impose separation ≥(1+|cos Δ|+|sin Δ|)/2 on that fixed normal. Each is a sufficient constraint, not a necessary test when a different separator is allowed. At distance ≥1.447 even two worst-case guarded displacements cannot cut the center distance below √2. Recheck all pairs regardless. The witness, not LP status, determines acceptance.

On failure, `proof` can disprove a profile despite allowing every sign, all face switches and guarded rotations. Represent each returned center coordinate and angle by its stated value ±.0005. For a relevant held role take **one** common box ±(.010+10⁻¹⁰) in its x, y and bearing. The extra 10⁻¹⁰ covers the reference reconstruction error, measured ≤2·10⁻¹⁵. Bound each of the four absolute projections above and the required support below using outward 10²⁴ interval arithmetic via `astra63_recoverbound298/verifier.py`. If one return has negative upper gap, it kills the entire current box. Otherwise bisect x, y and angle cyclically. Both children closed is required for a proof. A limit of 4095 nodes, depth 30, or no certificate means unresolved, never impossible. No search of which six to erase is performed here.

The stronger two-role-only check closes all boxes for held #124 against #120 and #127 in 1081 nodes, depth 15, with largest terminal upper gap below −3.53·10⁻⁷. The 205+7 negative control exposes the accounting trap: reusing the planted seventh slot without withholding #117 is detected in one node. Neither negative is a search result for a different return profile.

## Verification

Successful nominal placements are padded by applying 1.0000002·center+10⁻⁶ without scaling tiles. Their retained coordinates stay inside the .010 guards, including padding. The three exported 211-square CSVs have retained IDs in ascending order followed by the returned list. Each passes the pinned v20 decimal, Python, pandas default and pandas round-trip routes. Independent 10²⁴ interval verification of the serialized decimals checks all 22,155 pairs (wall-axis separation if coordinate distance >1.5, otherwise four SAT normals) and all walls; minimum pair gap ≥1.99999998·10⁻⁷ and minimum wall margin >3.10·10⁻⁶. Per-file hashes, exact bounds, displacements and parser outcomes are in receipt.json.

Independent portable replay reproduced the receipt and three CSVs exactly, using 1.98 CPU seconds / 110,188 KiB peak RSS.
