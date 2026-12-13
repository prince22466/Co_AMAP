# n184: the two-window return graph

**Stop: 182 with both windows, not 184.** Generating return seats after the window positions are known bought one whole square on 41 of 438 compatible pairs; 397 tied. A frozen return menu never paid more than 181. The original, unchanged n183 is a control and still beats both. There is no 184 or score offer.

From Co_Kaggle/g9 run `python -B -m autoresearch.temp8.dotty_1.astra63_windows184.run`. Reference: 28.55 CPU s, one worker, peak 130236 KiB, deterministic. Receipt SHA-256 `5373fd5b74e8e44b987aa252c23ea640dcbfaf4394856f5f00ca0cfa3aabe3f0`. Input geometry is only pinned S13 n183. Nominal centers use the vertex bounding-box midpoint at (6.9999465,6.9999465), nominal side 13.999893, target 13.9999.

### What gets charged

Release old labels 7,8,9,10,11,111,112,113,114,118,141. Retain the other 172 positions, without the prior L/B/U structure. The companion doorway argument motivates a set of **five** centers below y=4, one west and one east in the corridor, and **five** above y=5. The split is a necessary design input, not a guarantee of placement. This constructive experiment only claims results for its finite menu.

The generator uses the two explicit working windows in lower-left coordinates (see `wbox`, `ebox` in run.py):

- West x∈[2.460001,2.99985], y∈[4.35015,4.74985].
- East x∈[3.219001,4.7], y∈[4.20015,4.99985].

Include the supplied calibration pair W=(2.586,4.35,0), E=(3.821,4.925,θ8) as a special start; its west y is exactly at the lower threshold before padding. Use x∈[1,5] for the two return regions, y∈[2,3.99985] or [5.00015,7.5]. Try bearings 0, θ8, θ112, θ11, θ10, π/4, −θ8, −θ112 and admit old seats in the appropriate region. Angles are radians, zero-based source indices.

For fixed free bearing, intersect candidate support lines of the forbidden overlap polygons with one another and the region boundaries. Each incident holder must be within √2. Pre-filter near holders, check the true separating axes against the full paid host, remove center/bearing duplicates at 8 decimal places, and retain only legal events. There are 46 west and 49 east poses. Of their 2,254 pairings, 438 survive mutual SAT. Both arms use all 438 pairs, the same regions and the same bearings.

### When do the seats actually fit together?

1. **Independent baseline:** Without either port installed, 163 lower and 153 upper vertices include compatible groups of 4 and 5, respectively. Their union is a real 181-square packing, but adding two window squares independently would be invalid.
2. **Frozen:** Take those same vertices and remove all conflicts against both members of the selected pair.
3. **Linked:** Keep every frozen survivor. Recompute the support-line vertices with both window squares in the host, so that a new seat can depend on one or both of their faces. Merge and deduplicate, then recheck.
4. For each menu, make edges only for pairwise SAT-compatible vertices. Search cliques in the lower and upper graphs separately. If their best solutions are not mutually compatible, solve again on the combined graph with every cross-edge checked. Here all selected unions passed the cross-check. The caps of 5 per side are not silently imposed: the code checks that the finite individual maxima are smaller than 6. The clique recursion prunes by greedy independent-set coloring; a work limit aborts, never counts as infeasibility.

| Paid lower + upper | Frozen pairs | Linked pairs | Total incl. two windows |
| --- | ---: | ---: | ---: |
| 2 + 4 | 4 | 4 | 180 |
| 3 + 3 | 107 | 95 | 180 |
| 3 + 4 | 70 | 41 | 181 |
| 4 + 3 | 257 | 269 | 181 |
| 4 + 4 | 0 | 29 | 182 |

The frozen arm can individually pay four on either side, but never both on the same pair. In the linked arm **all 29** best rows use yW=4.74985 and yE=4.20015, the most staggered phase in this menu (8 distinct west choices and 5 distinct east choices). This is a finite-menu observation, not a continuous bound.

### Representative hard receipts

| Window indices | W, E | Frozen | Linked |
| --- | --- | ---: | ---: |
| (0,0) | supplied pair | 3+2+3 | 3+2+3 |
| (1,0) | upright W at (2.500156,4.500156), same E | 4+2+3 | 4+2+3 |
| (3,2) | upright W=(2.500156,4.74985), upright E=(3.534434,4.20015) | 3+2+4 | **4+2+4** |

For (3,2), the frozen lower positions are original #7, #9 and shallow #11. The new fourth is upright at (2.500156411,3.74985), exactly one pitch under W, simultaneously clearing E and #7. The upper four are #112, #118, #141 and a real reversed-grain return at (3.854235044,5.366803162,+.323264083). Two units are still missing relative to 184. There is no full profile to authorize a fit.

`receipt.json` lists the two port menus; each `matrix` row records west index, east index, then five fields for frozen and five for linked: available lower vertices, available upper vertices, lower maximum, upper maximum, joint maximum. Indices start at zero. The six representative arms save their poses and checks. The remaining three CSVs are source, unpinned independent, and supplied ports-only (174). Returned CSV order is 172 retained labels in source order, W/E when present, then the actual selected returns. Only source keeps all labels in original order.

The 438 comparisons are finite floating-point SAT graphs with overlap tolerances at most 10⁻¹¹; only the nine saved assemblies are claimed as interval-verified witnesses. For those, export 1.0000002·center+10⁻⁶ without scaling tiles and recompute every pair and wall in outward 10²⁴ interval arithmetic. The four pinned v20 routes (decimal, Python, pandas default and pandas round-trip) all pass. Peak parsed span is 13.999582778652307; minimum verified separation ≥1.99999998·10⁻⁷ and wall slack >.0001575.

Independent portable replay matched all nine CSVs and the receipt byte for byte, using 29.75 CPU seconds and 129,812 KiB peak RSS.
