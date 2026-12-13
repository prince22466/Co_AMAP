# n87: one physical key before either bank grows

**Stop: 84 joined, 86 unmodified donor, no physical 87.** The coupled construction preserves an actual path of touching unit squares from a common seat into both banks, but merely ties the unconstrained count of late deletion. That is a method/control distinction, not a score gain. No crop, imported pose, whole-box fit, PR/board edit, or upload.

From the G9 directory:

    python -B -m autoresearch.temp8.dotty_1.astra63_joint87.run

An optional output directory may follow. One thread, about 3.6 process CPU seconds. Receipt SHA-256 83ac3557f40fce1b5624a7759175bc49fee1f4135a44677c1bf56d354bccda0c. Only owned n86 poses are read. The n87 reference width 9.8388152699482707 is scalar only.

## Why this key and what it costs

Normalize owned n86 to the lower-left of its bounding box. Donor side 9.8205354074967484, test gate 9.8338152699482707, nominal construction C=9.833809. For the matching legal registration, add d=C−9.8205354074967484 to both coordinates of #28–61,73,75,77,79,81, to y of #62,63,64,65,66,68,69, and to x of #67,83,85,84; no change elsewhere. All labels are zero-based in the input.

At (3.5,3.5) a full upright key rests just right of #16 and above #20. It displaces exactly two members of the old transition: #74 and #21. Rather than adjust only those collisions, release #17,70,71,72,73,74,75,21,24,76,78,79,77, including four upright supports. Both banks can change material and register. This keeps 73; the new physical key makes **74**, so 13 are still owed. It is not a shared credit or a count of the key twice.

## Same finite budget, different time of committing to a bank

1. Use six local bearings: 0, ±the fold magnitude of #5 (35.26071°), ±the fold magnitude of #21 (40.47373°), and 45°. For each, project the thirteen released centers and the key onto its two axes. On each axis consider the original projection, its two unit-pitch neighbors, and the two separation offsets ±(1+|cos Δ|+|sin Δ|)/2. Also take the two key-side offsets extended by one pitch. Recombine register coordinates, retain centers in [2,6.8]², de-duplicate at nine decimals and require actual non-overlap with all 74.
2. There are 6,108 options (3,842 with x<y and 2,266 with x≥y), of which 106 touch the key. Compute full pair compatibility and a nominal contact graph; tolerance −1e−10 for separation and 1e−9 for contact. A bank state starts empty. A new square must touch the key or a previously grown member on that side and be compatible with every member. Equal chosen sets have identical reachable future masks, independent of order. Both arms use the **same complete bank tables**; no second generator, fit, random restarts or change to the phase budget.
3. Independent control: commit each bank to maximum count using its own register, without seeing the other bank. Rank ties by key contacts away from the corners, number of oblique seats, within-bank contacts and deterministic ID. The best individual counts are 7 and 5, represented by 904 and 1,094 distinct sets. The chosen individual controls physically verify as 81 and 79 including the host. Their sum minus 74 is **not** a feasible 86. Five cross-conflicts are listed in the receipt. Test every surviving subset of these committed choices, with and without requiring both banks to remain rooted.
4. Joint registration: retain the common key from the beginning. Cache each left registration by the complete bit mask of physical choices remaining to the other bank. A right growth history can be used if and only if every one of its seats lies in that mask, since occupancy is monotone. Filtering the cached right histories is therefore equivalent to carrying the left constraints at every extension. Optimize count, balance and the same contact/tilt tie-breaks. The actual returned witness is rebuilt alternately from the key, checking every inserted seat with all previously placed seats. The left chain is key→200→458→741→1660→1019. The right chain is key→10 and key→100→442→189→1706. These are catalog IDs, not donor labels. Every nominal chain contact differs from equality by less than 1.1e−14.

The left table exhausts at eight and the right at six (both empty). No pair with 7+5, 7+4 or 6+5 survives. The compatible ten-seat outcomes in this **finite, contact-connected** grammar are 39,329 at 7+3, 20,174 at 6+4 and 7,054 at 5+5. The result is not a general geometric bound.

| Construction | Beyond 74 | Actual count | Debt to 87 |
|---|---:|---:|---:|
| Unchanged source and registered control | n/a | 86 | 1 |
| New key only | 0 | 74 | 13 |
| Late join, maximum physical count | 5+5 | 84 | 3 |
| Late join, both banks still rooted | 7+1 | 82 | 5 |
| Joint key-first, both banks rooted | 5+5 | 84 | 3 |

The 84 late witness deletes both left interfacial seats #954 and #1656, leaving **no** surviving connection from the five left seats to the key on that side. The joint 84 keeps both connections. Keeping support connectivity is therefore possible without reducing the 84 count, but this phase family does not handle the missing three units.

Each recorded assembly is checked in nominal coordinates and again after multiplying center coordinates by 1.0000003 and adding 1e−6 to each coordinate. Side lengths remain exactly one. This final safety margin slightly separates the nominal contacts. All eight witnesses pass all walls, every pair, and pinned decimal, Python, pandas default and pandas round-trip v20 paths. Joint width 9.8338116501427, 3,486 pairs checked, minimum pair clearance >2.99e−7 and minimum wall slack >1.14e−6. No fit or further search is justified by these counts.

