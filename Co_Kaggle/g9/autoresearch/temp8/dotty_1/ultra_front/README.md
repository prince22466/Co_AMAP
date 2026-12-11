# Grow from empty: contact-front floorplanning with new angle births

**No score offer.** Predeclared score gates: S13 n19 side 4.885618083164127 (shooting box 4.88560), and S13 n20 grid 5.0 (shooting box 4.99970). S13 coordinates never enter the constructive search. All logged baseline comparisons use the achieved count and are made after construction. No external geometries, Kaggle upload, or changes to S13.

## Mechanism

Instead of fixing a crop, bank of poses, donor, periodic motif or row rule, generate a contact arrangement as the packing grows from empty. For a proposed orientation, the forbidden translation set around an existing square is the Minkowski sum of the two centered squares shifted to its center. Its vertices, intersections with container walls, and intersections of two different obstacles supply candidate positions. All candidates must separately pass true convex nonpenetration; a 1.8e−7 square inflation guards the final unit geometry. A small beam uses contact load, directional gravity, and pose/topology diversity. Trials compare one corner priority, four directional fronts, and four fronts with an optional first interior “suspension” born on a ray against a *prospective*, not yet occupied, support. The prospective support is not a permanent tile. Front positions are recomputed after every birth; the algorithm does not constitute a complete packing search.

A second construction removes the need to choose a candidate's angle from a fixed bank. For three inherited signed contact normals, touching imposes `u_i · p = b_i + h_theta(u_i)`. Left-multiply by the cross-product null vector of the three normals. Between cardinal support changes, this gives the single equation `A cos(theta) + B sin(theta) + C = 0`. Solve each isolated root, recover the center from the best-conditioned two normals, and recheck all three equalities, walls, and collision constraints. Non-isolated roots and contacts whose normal rotates with the *entrant* are outside the continuous-angle test. At a fixed angle the paired control also samples entrant-normal event locations. The effect of using the new angles is tested during early growth against identical prefixes and a matched beam, reserving two of the eight state slots for new-angle descendants in the treatment arm.

## Analytic controls

* Empty-box quincunx and quincunx-plus-row/column: all three growth arms recover n5 and n10. Fixed-bearing translation LP gives verified minima 2.707106809470819 and 3.7071068294708187, respectively, both within 5e−8 of the analytic widths. These are control recoveries, not improvements.
* Two planted three-contact angles +0.371 and −0.517 radians (including one tilted neighboring support) recover the analytic pose to <1e−14.
* In two separate true count controls, eight fixed same-bearing tiles form the halo of an isolated central vacancy. A candidate centered inside the one-square vacancy cannot reach beyond the halo, so its horizontal and vertical extents in that local frame cannot exceed one. The closest of the fixed bank angles exceeds the cavity width by 0.02146 or 0.00658. The exact event inserts a ninth tile into the vacancy at its previously unsampled angle, and both layouts pass pinned v20 through all three parsers. The entire tilted 3×3 is deliberately only a mechanism control and does not beat n9 S13.

## Bounded outcomes

| Predeclared target | Best legal count from empty | Best verified width after bounded angle release | S13 at achieved count |
|---|---:|---:|---:|
| n19 @ 4.88560 | 17 | 4.707111277986410 | 4.675530093604554 (n17) |
| n20 @ 4.99970 | 18 | 4.858415529531258 | 4.822875655532299 (n18) |

* 12 primary beam models generated 12,313,079 legal insertion incidences (not that many unique coordinates). The best fixed-bearing translation widths at n17/n18 were 4.816496653587589 and 4.950214204052722. The corresponding runs reached the stated count before numerical polishing, and the polished witnesses pass all three independent parser routes.
* Terminal three-contact extension contributed no legal birth: 1,142,044 screened triplets and 79,086 in-box isolated signed-contact roots in the audited terminal ensembles, all rejected for full legality.
* In 16 matched early-growth tests, 1,764 legal novel-angle incidences were generated, and 14 selected final treatment layouts actually retained a novel-angle birth. Treatment got the same count in 15 pairs, lost one tile in one pair, and never gained a tile. After one bounded angle-polish per arm per target, the novel-angle branch's best widths remained 4.707302026706241 (n17) and 4.858722576484359 (n18), both behind the same-count incumbent.
* All 96 recorded control/raw/repaired CSVs in the two final certificates were accepted by checksum-pinned local Kaggle v20 using direct decimal CSV, Python float strings and default pandas parse/resave. For the late polish, legal decimal sides, not optimization residuals, determine the table.
* These are lower witnesses plus bounded comparisons, not general upper bounds for either count. The proof of the cavity controls is restricted to their specified planted central vacancy. No estimate of competitive score movement is implied.

## Replay

From `Co_Kaggle/g9` containing the pinned S13 CSV and shared v20 scorer:

```sh
bash autoresearch/temp8/dotty_1/ultra_front/run.sh front_replay
```

Requires g++ (C++17), NumPy, pandas and SciPy. Full receipts are produced by replay; checked-in compact summaries and selected CSVs preserve the actual audited outcomes. Dotty_1 independently re-read all 96 stored validation CSVs directly and through both pandas serializations. No listed witness is a competition submission.
