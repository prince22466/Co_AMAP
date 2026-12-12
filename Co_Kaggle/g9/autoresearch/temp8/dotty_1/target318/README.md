# Sustained n318: owned-donor mixed-seam expansion

**No offer. Stop this seam-wound route.** Actual target = 318 unit squares with certified side strictly below **18**; stretch **17.9844**. S13 has no n316, n317, or n318 poses (grid fallback). The prescribed owned S13 donors n307 and n308 verify on all four routes, at exact decimal sides **17.97923096038396305** and **17.99555404736919700**. No target or external poses were read. Do not frame-project either of the loose n318 diagnostic packings as a gain.

## Numerical family

Identify contacts on the interface between axial and tilted tiles, choose 10 or 11 well-spaced prospective entrances, and open short normal gaps with a tapered displacement field. Diffuse the field over the donor contact graph to avoid moving just an isolated tile. Seat one entrant at each planned throat using a local radius-.43 clearance proxy, then increase all entrants together through **.43 / .59 / .78 / .91 / 1 / 1**. Equivalent box sequence **18.180 / 18.112 / 18.061 / 18.022 / 18.001 / 17.9844**. All tiles are released for the final full-size fit. Matched control uses **identical entrant positions and sizes**, the same iterations and donor coordinates but no crack-opening field. Eight matched starts: two donors × four seam allocations.

Full-size terminal outputs are scored only after independent feasibility repair. Best verified full side **22.257635042268788** wound versus **22.388815030278113** matched, both loose fallbacks and worse than the exact side-18 grid. Best terminal squared-overlap loss **2.54329** wound versus **2.40479** matched; best peak local violation **0.18473** versus **0.18957**. The aggregate tilt credit still clears the necessary budget in **7/8** wound and **6/8** matched. Meeting that necessary tilt budget does not imply good local placement. The initial local throats and resulting arrangement remained severely crowded even while the added cohort was sub-unit.

For the best two terminal soft states per arm, try local fixed-angle placement under both strict (17.999999) and stretch targets, removing at most 14 conflict-ranked tiles. **None** closed, so there is no verified ≥304 subpacking from this tested extraction (not a capacity upper bound). The predefined continuation gate required either a certified full n318 improvement or certified ≥312 below 18 with adequate terminal tilt. Neither happened. No further seam-pressure escalation.

## Separate one-entrant aperture diagnosis

Freeze the exact donor centers recentered to the target square. Sample **83,521** entrant centers and **48** bearings, solve the maximum side along every separating-axis disjunction, and add a nearest-grid containment guard. For a true entrant side \(s\), a sample center within Euclidean \(\rho\) and bearing error \(\delta\) can preserve an inscribed square of side at least \((s-2\rho)/(1+\delta)\). The conservative screen therefore uses sampled maximum \(s_0\) to bound \(s\le s_0(1+\delta)+2\rho\) with a small edge guard. For movable donors, independent shifts up to \(d\) per coordinate and rotations up to \(\epsilon\) still contain their fixed concentric inset squares of side \((1-2\sqrt2 d)/(1+\epsilon)\).

| Donor | Frozen entrant upper width | Even with donor shifts ±0.03 and rotations ±0.022 rad |
|---|---:|---:|
| n307 | 0.769512 | 0.860461 |
| n308 | 0.721993 | 0.765172 |

The sampled maxima near the mixed seams equal the overall sampled maxima on both donors; even those apertures are far smaller than a unit entrant. This is a guarded finite screen for the stated recentered neighborhoods and one entrant; it does not exclude large collective topology changes or a donor-free packing.

## Replay

From repository `Co_Kaggle/g9`:
```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
D=autoresearch.temp8.dotty_1.target318
python -Wignore -m "$D.seam_growth" submission_13.csv seam_growth
python -Wignore -m "$D.witness_audit" seam_growth
python -Wignore -m "$D.entrant_net" submission_13.csv entrant_net
```

Source: `seam_growth.py`, `witness_audit.py`, `entrant_net.cpp`, `entrant_net.py`; shared numerics under `ultra_benchmark`. Primary `seam_growth/receipt.json` SHA-256 `36dc01d8343764fb638becd33f79931ceb96623f93edd2eb280a7ab516681faf`. Independently revalidated both saved n318 CSVs in four routes (archival decimal, Python float repr, pandas round-trip, pandas default); transcript `seam_growth/four_route_audit.json` SHA-256 `ec030447228706933c0875805d4dc655da0b5b1e2c16ebad54d9028095652a51`. Wound full diagnostic `9b22e5c615c294e2c4cfbf164facc208bfb3cbcc4e51d70b57b5ece57ec8bf24`, matched `60d233c4d1d7ef5a619a28dce5176912c364f93ff3067ab2e789d167ff8ce7ee`. Separate `entrant_net/receipt.json` SHA-256 `b24dca517c3b4bfbbb7942a789dcb2af0454035404b1df4b2493859bbe0afe4c`; generated arrays and executable are not offers. No GitHub writes or Kaggle action.

A clean independent main replay in a separate output directory took **47.747 s wall / 90.321 s user / 0.537 s sys** and matched the primary preregistration, receipt, and both saved CSVs byte-for-byte.

In the draft the two exemplar CSVs and full primary receipt are archived as `.gz`. Unpack them to run the audit against saved bytes, or use the clean generated replay directory as shown.
