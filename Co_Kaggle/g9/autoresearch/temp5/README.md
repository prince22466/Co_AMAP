# Temp 5 reported packing targets

Temp 5 ranks sizes by potential v20 score savings against Submission 9, calculated as `(Submission 9 side − published side) / √n`. Each target is the side in the supplied leaderboard snapshot. A size is solved when the complete layout passes the pinned v20 verifier at or below its target from the decimal CSV and after a float64 CSV round trip. [Pinned targets](targets.csv) · [Published snapshot](../../competition_material/pusblished_scores.txt) · [Submission 9 receipt](../common/records/2026-12-09/submission_9.json)

The research records summarize the source of each gain and the computation logged for each search method. [Temp 5 records](../temp5_records.md)

| n | Published target | Best accepted side | Remaining side gap |
|---:|---:|---:|---:|
| 367 | 19.667547420661 | 19.667547420661 | target met |
| 491 | 22.661647867371 | 22.661647867371 | target met |
| 738 | 27.656970073001 | 27.673041202482 | 0.016071129 |
| 456 | 21.834217586871 | 21.846667192844 | 0.012449606 |
| 794 | 28.666983266916 | 28.681107141181 | 0.014123874 |

Two targets are met using public packing coordinates followed by local verification. The best accepted layouts for n = 456, 738, and 794 are from Submission 9. Matching all five published sides would save 0.003088665 v20 points and bring the total to 22.075613532. Replacing just the two accepted groups would save 0.001412835 points and give an estimated v20 score of 22.077289362. [Results with full precision](results.csv) · [Candidate verification](audit/verifications.json) · [Accepted groups](audit/verified_improvements.csv)

## What changed in the public frontier

The latest Hopper Records output supplies new geometries for n = 367 and 491. After symmetry and assignment to Submission 9, only 2 of 99 tilted pairs at n = 367 and 1 of 118 at n = 491 have centers within 0.15 units and angles within 4°. The downloaded Nevska Explorer output has the Submission 9 sides to 12 decimal places across the five targets. [Hopper Records notebook](https://www.kaggle.com/code/goodpjw2008/squares-in-squares-hopper-records-lb-22-07716?scriptVersionId=380392784) · [Alignment](public_refresh/public_topology.json)

- At n = 367, Penguin supplied the new periodic-weld seed. Hopper Records reports that five runs of Ross Wade’s wider-move hopper improved it by about 0.00048 in puzzle score, with contact polish adding about 0.0000125. The Hopper ledger credits Areeb Ali with independently reaching the same packing earlier. The downloaded coordinates pass all three parser checks at side 19.66754742066081.
- At n = 491, Penguin’s new seed accounts for about 0.00064 of the puzzle-score gain. Hopper Records reports another 0.000045 from five wider-move runs and contact polish. The raw output is about `1.29e-13` above the exact pinned decimal target. A fixed-angle center LP with a `7e-15` contact clearance brought it to 22.661647867370968 or below in all three parser checks.

[Contributor credits and experiment log](https://www.kaggle.com/datasets/goodpjw2008/squares-in-squares-union-register-packings) · [Downloaded credits](public_refresh/hopper_per_n.csv) · [Raw coordinates scored](public_refresh/hopper_target_verification.json) · [n = 491 precision check](public_refresh/hopper_491_polish.json)

The refreshed donor screen used 28 improved larger layouts. It checked 3,273 square-crop trials at the remaining targets and another 3,273 at sides 0.009 wider. The strict crops reached 451 of 456, 735 of 738, and 790 of 794. Upright borders around smaller layouts were also screened. The smallest measured border deficits were 0.024731, 0.027174, and 0.017160 side units respectively. [Strict crops](public_refresh/new_crop_trials.csv) · [Wide crops](public_refresh/new_crop_warm_trials.csv) · [Border screen](public_refresh/new_border_screen.json)

## First search pass

| Search | Scope | Result |
|---|---:|---|
| Local seed inventory | 2,118 CSV files scanned | Retained 116 geometrically distinct seeds in the working bank, including layouts with one or two squares missing. [Seed manifest](bank/manifest.csv) |
| Translated square crops | 382 larger sources and 5,420 side-and-orientation trials | No complete target packing. [Crop results](crops/trials.csv) |
| Interior slab cuts | 2,580 donor-and-box combinations and 686,437,043 paired cuts | At the published sides, the best constructions were two squares short at every size. [Cut results](slab_run/trials.csv) |
| Rectangle and row searches | Two composition grids and 7,744,788 shared row-exchange plans | At least one seed fit all but one square at each target. Row exchange produced full layouts above the target for n = 456 and n = 794. [Composition 30](composition30/trials.csv) · [Composition 32](composition32/trials.csv) · [Row results](row_sweep/trials.csv) |
| Two-layer merge | 28,634 pairs at target and near-target boxes | The compatible unions remained one square short. [Target box](layers/exact_trials.csv) · [Expanded box](layers/warm_trials.csv) |
| Insertion and full-layout pressure refit | 180 starts and 35 deeper refits | Each size produced a complete alternate. None improved the verified side. [Screens](insertion_refits/screen.csv) · [Refits](insertion_refits/refits.csv) |
| Finite junction repack | 72 local models | 27 failed the clique bound, and the solver ruled out the other 45 finite candidate sets. [Junction results](junction_scan/trials.csv) |
| Shifted larger-donor joins | 40 finite models over irregular seams | All reached their time limit. [Shifted-donor results](shifted_donors/trials.csv) |
| Shifted joins with a fixed exterior | 60 local models with phase-aligned sites from larger donors | 37 failed the clique bound, and the solver ruled out the other 23 finite candidate sets. [Localized join results](local_shift/trials.csv) |
| Separating faces and contact-guided ejection | 10 mixed-integer runs and 22 ejections | No shorter full layout. The verified ejection donors also exceeded the published side at their respective counts. [Face results](contact_switch/trials.csv) · [Ejection results](stress_donors/trials.csv) · [Contacts and dual weights](stress_donors/contacts.json) |

The immediately available donors that fit the target contain 366, 490, 737, 455, and 793 squares respectively. The whole-box shifted-donor models remain unresolved under their time limits. The local results apply to the generated sites and the chosen fixed exteriors. [Verified predecessor coordinates](predecessors.csv)

## Connected bands and GPU search

| Search | Scope | Result |
|---|---:|---|
| Connected-band repacking | 52 finite models across all five sizes | Released a strip along connected tilted squares and repacked its junctions while holding the exterior fixed. The solver ruled out 34 candidate sets and reached its time limit on 18. [Band trials](band_corridors/trials.csv) |
| Rigid band segments with full-layout repair | 40 insertion starts across all five sizes | Moved sections of each tilted band as rigid groups, then released the individual squares for pressure repair. No start came close enough to apply the shared clearance dilation and run v20 verification. [Segmentation trials](segmented_bands/trials.csv) |
| OpenCL recombination pilot | 24 GPU starts and 4 CPU refits at n = 367 and n = 794 | Combined layouts and bent tilted bands with the shared pressure kernel on the local Intel Iris Graphics 540. The closest layouts passed the scorer and were wider than Submission 9. [Shared kernel](../common/cpp/opencl_pressure.cl) · [Pilot verification](gpu_smoke/result.json) |
| OpenCL recombination across all targets | 3,600 GPU starts and 30 CPU refits | The GPU batch calls took 62.4 seconds in total. The closest layout at each size passed v20 with both CSV parsers and was wider than Submission 9. [GPU screens](gpu_recombination/screen.csv) · [CPU refits](gpu_recombination/refits.csv) · [Verification](gpu_recombination/result.json) |

## Temporarily resizing squares

The mixed-size objective reuses the shared pressure kernel for unchanged unit squares and adds exact separating-axis tests for pairs containing a resized square. The unit-size control agreed with the original kernel. The independent geometry check matched all 120 generated layouts, with a maximum directional derivative error of `1.05e-9`. Every scored layout uses unit squares. [Shared pressure kernel](../common/cpp/pressure.cpp) · [Mixed-size extension](grow_energy.cpp)

The vacancy scan identified 54 distinct donor and site pairs across all five sizes. The largest sampled cavity side for each size fell between 0.5968 and 0.6562. Three schedules tested each site, inserting a unit square directly, growing a smaller square in 13 stages, and growing it while temporarily shrinking the two nearest neighbors. The 162 schedules led to 15 final refits. All three verified full layouts came from n = 367. The closest used gradual growth and spanned 19.745431772347, which exceeds the 19.681510828511 incumbent. [Insertion screens](growth/trials.csv) · [Refits and verification](growth/result.json)

On the complete incumbent layouts, the shared contact LP identified 11 pairs carrying the box constraint. The second test temporarily shrank the squares at those contacts by up to 44%, shifted them along the contact tangent, and restored them while drawing the box down to the published side. The 132 starts led to 15 verified refits. The closest side at each size stayed above its incumbent. [Stress-release screens](stress_release/trials.csv) · [Refits and verification](stress_release/result.json)

The one-square-short predecessors have substantially different tilted regions from their full incumbents. For each predecessor, the alignment minimized total squared center distance plus squared angle change in radians, choosing the best of eight square symmetries. A pair counts as close when its centers differ by less than 0.15 units and its angles by less than 4°. The last column counts pairs in which either square tilts more than 4°. The differences favor searches that can rebuild the tilted band and its junctions. [Alignment data](band_alignment.csv) · [Alignment runner](band_alignment.py)

| n | Close matches across all pairs | Close matches among tilted pairs |
|---:|---:|---:|
| 367 | 257 of 366 | 0 of 82 |
| 491 | 258 of 490 | 0 of 177 |
| 738 | 443 of 737 | 8 of 241 |
| 456 | 266 of 455 | 0 of 162 |
| 794 | 567 of 793 | 98 of 279 |

## Donor seam search

For each donor and displacement, the fixed and shifted copies are each internally nonoverlapping. The shared bipartite matcher finds the largest compatible union of those copies. The search applies the two box dimensions in both orders. The oblique variant uses a measured tilted lattice direction for the first cut. Each maximum applies to its specific two-copy union. The strict test boxes reserve `5e-7` below the published sides for coordinate clearance. [Seam runner](band_seams.cpp) · [Shared matcher](../common/cpp/layer_matching.hpp)

| Search | Scope | Result |
|---|---:|---|
| Axial seams | 598,416 plans over 1,653 donor and box combinations | Two squares short at each published side. The wider boxes reached one short at n = 367, 456, and 491. [Axial logs](band_seams) |
| Oblique seams | 114,034 plans over 1,046 donor and box combinations | Two squares short at each published side. The wider boxes reached one short at n = 456. [Oblique logs](band_oblique) |
| Joint selection over four shifted layers | 102 finite models | Removing dominated vertices and resolving degree-one vertices preserved the exact maximum in 100 exhaustive controls. The solver proved 35 models unsatisfiable, the reduction ruled out one more, and 66 reached the time limit. [Joint results](joint_seams/result.json) · [Trials](joint_seams/trials.csv) |
| Iterated bipartite exchanges over the joint layers | 102 cases | The largest layouts remained two short at the published sides for the tested shifts. Soft runs reached one short at n = 367, 456, and 491. [Exchange results](seam_exchange/result.json) · [Trials](seam_exchange/trials.csv) |
| Joint selection seeded from the matching layouts | 20 retries chosen from the 66 timeouts | Transferring a feasible matching through graph reduction passed 100 exhaustive controls. Six additional models were proved unsatisfiable and 14 reached the new time limit. Each of the 66 unresolved graphs in the first run was connected after reduction. [Retry results](joint_seeded/result.json) · [Trials](joint_seeded/trials.csv) |
| Shared row refill on the new seam layouts | 34,869,162 plans from 79 seed layouts | The best strict result remained two squares short at every size. The wider boxes reached one short at n = 367, 456, and 491. [Refill results](seam_refill/result.json) · [Per-size logs](seam_refill) |
| Inserting the missing squares into the new seam layouts | 280 OpenCL starts across all five sizes and 25 CPU refits | Used two separate insertion sites for layouts two squares short. Fourteen full layouts passed v20 both before and after the float64 round trip. Every size remained wider than its Submission 9 layout. [GPU screens](seam_insertions/screen.csv) · [Verification](seam_insertions/result.json) |

The strict seam layouts included different tilted bands. The best axial result at n = 367 had zero close tilted matches out of 136 when aligned against its one-square-short predecessor. The corresponding comparison at n = 738 had zero out of 246. The same test found 109 of 129 close tilted pairs in the best axial result at n = 491, and one of 179 in the best oblique result for that size. The best axial and oblique layouts at each target passed v20 and the float64 round trip with their actual count of `n − 2` squares. [Seam alignment](band_seams/alignment.csv) · [Partial layout verification](band_seams/verification.json)

## Moving the contacts of full packings

| Search | Scope | Result |
|---|---:|---|
| Joint angle and separating-face changes | 90 mixed-integer models and 20 final refits | Eight linearized models reached an optimum and 82 reached the time limit. Sixty runs selected at least one alternative face in the linearized model. All 20 saved full layouts passed verification and were wider than Submission 9. [Model data](rotating_contacts/trials.csv) · [Verification](rotating_contacts/result.json) |
| Nonlinear contact multipliers | 80 starts, including 60 with a requested face switch | The analytic objective agreed with the shared pressure kernel in 40 controls. Thirty-one runs satisfied the requested old-face overlap at their final iterate. All 20 checked complete layouts were wider than Submission 9. [Kernel](contact_augmented.cpp) · [Trace](contact_duals/stages.jsonl) · [Verification](contact_duals/result.json) |
| Angle optimization with exact translations | 50 starts and 1,915 LP calls | The dual-derived angle gradient agreed with 20 finite-difference controls. The solver returned 1,896 optimal translation LPs. The closest checked layout at n = 367 was 0.0000000144 wider than Submission 9. [Model data](angle_envelope/trials.csv) · [Verification](angle_envelope/result.json) |
| Open and then re-close a contact group | 80 seven-stage paths | Seventy-eight paths opened at least one contact. Three ended with a different separating face among the released contacts. Fifteen saved layouts passed both verification modes. The closest n = 367 layout had a side of 19.681510829748, about `1.24e-9` above the incumbent. [Path data](contact_continuation/trials.csv) · [Verification](contact_continuation/result.json) |

## Generating tilted lattices and corner grids from scratch

Ostashev reported building a tilted band before packing the surrounding upright corners and re-hardening the layout. Temp 5 independently generates the full tilted lattice inside the box. It partitions four corner grids into disjoint regions, then uses the shared bipartite matcher to select the largest compatible union for each partition. Staircase partitions let the left and right corner boundary vary by row. The individual matching optima apply to the generated seats. [Ostashev’s construction](https://ostashev.ai/square-packing/) · [Temp 5 generator](corner_lattice.cpp) · [Shared matcher](../common/cpp/layer_matching.hpp)

| Search | Scope | Result |
|---|---:|---|
| Fixed cuts between corner grids | 623,700 plans | The strict boxes held at most 364, 487, 733, 450, and 789 squares in target order. [Phase and partition logs](corner_lattice) |
| Staircase cuts and contracted tilted grids | 3,326,400 plans | In boxes 0.025 wider than published, with tilted lattice spacing 0.992 and up to 0.018 overlap across the two grids, the matching found 368, 492, 741, 457, and 796 sites in target order. These starts required repair to unit-square clearance. [Staircase logs and seeds](corner_stairs) |
| Re-hardening staircase layouts | 378 GPU starts and 30 CPU refits | Five layouts passed both verifiers, three at n = 491 and two at n = 456. All exceeded their incumbent sides. [GPU screens](corner_rehardening/screen.csv) · [Verification](corner_rehardening/result.json) |
| Prefer upright centers among complete matching layouts | 1,663,200 plans | Reversing the matching traversal selected complete starts with fewer contracted tilted squares. At n = 367 the medium-box seed used 129 tilted squares, compared with 283 in the first staircase seed. [Upright-preference logs](corner_upright) |
| Re-hardening layouts with more upright squares | 347 GPU starts and 30 CPU refits | Sixteen layouts passed both verifiers, with at least one at every target. The shortest n = 367 layout spanned 19.730323079121. Submission 9 stayed shorter at each size. [GPU screens](upright_rehardening/screen.csv) · [Verification](upright_rehardening/result.json) |

## Independent tilted regions and exact fractional crops

The two-lattice search generates independent phases and angles on either side of a straight or bent seam. It uses the shared matcher to join the tilted grids, then fills around them with the four wall-aligned grids. The joint model chooses all three layers together using the common SAT solver. Its wider version also offers upright seats near vacancies. [Two-lattice generator](two_lattices.cpp) · [Joint model](two_lattice_joint.py)

| Search | Scope | Result |
|---|---:|---|
| Match two tilted regions and refill the corners | 10,768,010 corner plans | The strict boxes held at most 364, 486, 733, 449, and 788 squares in target order. Independent phases did produce full-count soft starts at four sizes. [Trials and seed layouts](two_lattices) |
| Optimize both tilted regions and the upright layer jointly | 90 finite models and 17 refits | Twenty-five soft models reached full count, including one SAT result. The solver proved 34 cases unsatisfiable and reached its time limit on 31. The accepted full layout at n = 456 was wider than Submission 9. [Trial log](two_lattice_joint/trials.csv) · [Verification](two_lattice_joint/result.json) |
| Re-harden the two-lattice starts | 347 GPU starts and 25 CPU refits | The accepted full layout at n = 738 was wider than Submission 9. [GPU screens](two_lattice_rehardening/screen.csv) · [Verification](two_lattice_rehardening/result.json) |
| Chain translated interior crops along a staircase | 592,064 crop-window searches at the published sides | All five layouts passed v20 and the float64 round trip with one square missing. The best n = 367 chain used two gadgets with an extra 5 squares over the underlying grid. [Catalogue and chain recipes](fault_chain) · [Partial layout verification](fault_chain/verification.json) |
| Test a wider fault chain | 433,355 more crop-window searches, 0.009 above each published side | Each catalogue still reached one square short, even with the tip-compatibility constraints relaxed in the upper-bound calculation. [Wider chain recipes](fault_chain_warm) |
| Slide the fault-chain gadgets and refill with multiple phases | 504 matching variants and 14 joint models | Seven joint models were ruled out and seven reached their time limit. There were no full-count layouts. [Variants](fault_rearrange/trials.csv) · [Results](fault_rearrange/result.json) |
| Insert into the verified one-short fault chains | 51 GPU starts and 20 CPU refits | Four refits passed v20 and the float64 round trip. Their sides were wider than Submission 9. [Verification](fault_insertion/result.json) |
| Allocate exact fractional margins across recursive cuts | 1,258,431 crop-window searches | The DP allocates the horizontal or vertical fractional part to one child at each cut. The best count was still one short at all five sizes. [Generator](fractional_composition.cpp) · [Per-size results](fractional_composition) |

The strict fault chains for n = 367, 491, and 738 have materially different tilted layouts from the previous one-short packings. After symmetry and assignment, they had 0 of 112, 2 of 227, and 0 of 305 close pairs involving a tilted square, respectively. The other two chains reproduced the earlier predecessor shapes. [Alignment and verification](fault_chain/verification.json)

## Insertion capacity and contact replacements

The insertion LP lets one square change size and uses the shared separating-axis geometry to move the other squares at a fixed container side. It chooses separating faces for each LP, optimizes the rotations using the LP's duals, and tries alternate faces near the insertion. The native augmented-Lagrangian variant also changes positions, rotations, and insertion size. Its square-size derivative matched independent central differences. The capacity values below use a geometric residual under `2e-8`. A competition layout needs one full unit square at that site, plus the complete CSV checks.

| n | Largest LP insertion | Largest native insertion |
|---:|---:|---:|
| 367 | 0.707421 | 0.667547 |
| 491 | 0.704456 | 0.723299 |
| 738 | 0.691818 | 0.656967 |
| 456 | 0.751111 | — |
| 794 | 0.701529 | 0.711273 |

| Search | Scope | Result |
|---|---:|---|
| Maximize the insertable square | 48 LP starts, 32 native starts and 30 unit-square refits | Three full LP refits passed v20 and the float64 round trip, all for n = 367. The smallest accepted side was 19.745985498519. [LP trials](insertion_capacity/trials.csv) · [Native trials](insertion_augmented/trials.csv) |
| Resize a load-bearing square in the full incumbent | 30 angle-optimization starts and 60 zero-slack fixed-angle LPs | The solver ruled out all 60 sampled fixed-angle contact systems at the published sides. There were 15 verified full refits above incumbent. [Fixed-angle checks](incumbent_capacity/hard_checks.json) · [Full refits](incumbent_capacity/result.json) |
| Temporarily use equal-area rectangles | 32 continuation paths and 10 refits | The paths use side lengths `exp(a)` and `exp(-a)`, then set `a = 0` for every square. Twenty full candidates passed both CSV checks and stayed above incumbent. [Native objective](aspect_contacts.cpp) · [Verified sides](aspect_continuation/result.json) |
| Move a single blocking square | 24 start boxes, 744 states and 372,400,611 contact events | The native sweep tests intersections of the separating-axis boundaries with one another and the box. One-blocker moves reached new legal one-short layouts. No move opened two compatible slots for one removed square. [Native sweep](contact_ejections.cpp) · [Run log](contact_ejections/runs.json) |
| Replace two blockers with three squares | 16 start boxes, 112 states and 44,329,440 pair compatibility checks | The first two search levels also considered poses intersecting two existing squares. None of the sampled replacement sets contained three pairwise compatible poses for the same two blockers. [Run log](contact_ejections_pairs/runs.json) |

The native sweep uses sampled angles and a bounded beam of legal one-short layouts. Synthetic controls exercised direct insertion, replacing one square with two, replacing two with three, and rejection of an overfilled grid. An independent separating-axis check confirmed the reported blocker for 300 proposed moves. After three successive moves per target, the five resulting one-short layouts passed v20 and the float64 CSV round trip at or below their published sides. [Synthetic controls](contact_ejections.py) · [Branch controls](contact_ejections/branch_controls.json)

## Fitting coupled replacements

The contact sweep kept the best overlapping three-square replacement for each pair of removed tiles. Each proposed square fit the stationary exterior. The continuous search first moved the three new centers with angles fixed, then released larger neighborhoods and grew the replacements back to unit size. It uses the shared linear step with a movable-square mask. A synthetic control repaired three overlapping replacements at a fixed side and kept all six exterior squares fixed. [Contact sweep](contact_ejections.cpp) · [Fit runner](coupled_ejections.py) · [Shared linear step](../common/polish.py)

The regional pass tested 80 starts across all five sizes and released up to 58 squares per fit. Two complete refits for n = 456 passed both CSV checks. The better one measured 21.906184909298, above the 21.846667192844 incumbent. The broader pass used 32 starts, released the whole layout in its last stage, and produced no accepted complete refit. Together the two sweeps visited 67,250,634 contact events and performed 15 full refits. [Regional pass](coupled_ejections/result.json) · [Whole-board pass](coupled_ejections_wide/result.json)

| n | Smallest target violation with up to 58 movable squares | Smallest target violation with all squares movable | Uniformly squeezed Submission 9 |
|---:|---:|---:|---:|
| 367 | 0.027860 | 0.015926 | 0.000855 |
| 491 | 0.027068 | 0.014135 | 0.000806 |
| 738 | 0.023645 | 0.009286 | 0.000685 |
| 456 | 0.023069 | 0.007377 | 0.000681 |
| 794 | 0.025462 | 0.013123 | 0.000581 |

These are worst pair or wall violations from the shared pressure kernel, in side-length units. The squeezed incumbents scale centers toward the box center and keep all squares unit size. Each still overlaps and serves as a starting-point comparison. [Regional traces](coupled_ejections/trials.csv) · [Whole-board traces](coupled_ejections_wide/trials.csv) · [Incumbent controls](coupled_ejections/controls.json)

## Sparse resizing of the complete incumbent

At each published side, the LP minimized weighted reductions in individual square sides with the incumbent rotations fixed. A second solve reweighted the cost to favor changing fewer squares. Across 30 starts, between 10 and 55 squares became smaller and the numerical geometric residual stayed below `2.34e-8`. The continuation perturbs nearby squares, then restores all sides to one. Ten full refits passed v20 and the float64 CSV round trip. All ten stayed above their incumbents. The smallest excess was 0.000163808 at n = 456. [LP and continuation](sparse_relief.py) · [Trial log](sparse_relief/trials.csv) · [Full verification](sparse_relief/result.json)

## Force-guided hops and growing bands from fresh donors

The Boxed In Sub, Mapping the Packing Frontier, and Verified Packing Lab exports each contained all 1,000 puzzles. All nine target groups passed both v20 CSV checks and matched Submission 9 to 12 decimal places for n = 456, 738, and 794. [Boxed In Sub](https://www.kaggle.com/code/jazivxt/boxed-in-sub) · [Mapping the Packing Frontier](https://www.kaggle.com/code/areebbb/squares-in-squares-mapping-the-packing-frontier) · [Verified Packing Lab](https://www.kaggle.com/code/dennis6886/squares-in-squares-verified-packing-lab) · [File hashes and exact checks](public_refresh/later_public_portfolios.json)

The native CPU runner uses Ross Wade’s contact forces, local repair, and LP compactor. It tried the original Hopper and a wider variant that perturbs up to 18 squares before the local fit. Six larger donors supplied 60 deletion starts, ranked after compaction, and one deletion per donor went into the Hopper. Across 18 searches it tried 21,309 moves, 8,296 with the wider configuration, and accepted 26 local improvements. The strongest deletion path came from n = 795 and ended at 28.684181192 for n = 794, still 0.003074051 wider than Submission 9. [Ross Wade’s code and data](https://www.kaggle.com/datasets/rosswade/growing-packings-code-and-data) · [Runner](wade_hopper.py) · [Deletion results](wade_hopper/deletions.json) · [Hopper trials](wade_hopper/trials.csv)

Interior axial cuts and diagonal band extensions tested 10,307 arrangements from 30 smaller donor layouts. Growing n = 586 by three strips gave a verified n = 738 layout at 27.707106781313. Growing n = 741 by one strip gave a verified n = 794 layout at 28.707215350546. The best accepted n = 456 donor was one square short. Seven whole-layout refits explored those new configurations and stayed above Submission 9. [Growth trials](band_growth/trials.csv) · [Growth verification](band_growth/result.json) · [Final refits](band_growth_refits/result.json)

Three follow-up searches from the n = 795 deletion tested 4,711 more proposals. The best complete layout for n = 794 passed all three parser checks at 28.684155601619, which is 0.003048460 above the incumbent. [Follow-up verification](wade_hopper_followup/result.json)

The refreshed fault-chain donors reproduced the previous one-short geometries for n = 456 and 794 and produced a different 737-square layout under the n = 738 target. Compared with the earlier n = 738 fault chain, 42 of 178 tilted pairs moved beyond the alignment threshold. The ejection search explored 75 states and 72,814,742 sampled contact events from this new layout at the target and two slightly wider sides. Every run stayed one square short. [Layouts and verification](refreshed_fault/available_alignment.json) · [Ejection search](refreshed_ejections/runs.json)

A separate sweep used all 1,000 refreshed donors for fractional crop composition. Across 3,821,174 crop sweeps, the three exact target boxes still held at most 455, 737, and 793 squares in the generated layouts. The saved layouts passed all three CSV parsing checks at their respective counts. [Refreshed compositions](refreshed_fractional/verification.json)

## Rectangular detours and coupled replacement

The rectangular pressure kernel gives each pair of container walls its own dimension. Square-box outputs matched the existing kernel exactly on the control pose. An independent separating-axis calculation and ten finite-difference checks verified the rectangular energy and gradient. [Shared pressure](../common/cpp/pressure.cpp) · [Controls and runner](rectangle_continuation.py)

| Search | Scope | Result |
|---|---:|---|
| Insert or relax in a rectangle, then return to square | 112 paths and 6 final refits | Each size produced accepted full layouts. The nearest to improving Submission 9 was n = 456 at side 21.846799718978, 0.000132526 wider. [Verification](rectangle_continuation/result.json) |
| Compose crops with different horizontal and vertical margins | 9 rectangles and 1,613,739 crop sweeps | The maximum counts were 455, 737, and 793. [Profiles and results](rectangle_composition) |
| Crop both public donor portfolios to near-square rectangles | 33 profiles and 321,246,772 visited window positions | The strongest crop for each target remained one square short. [Crop summaries](rectangle_crops/summary.csv) |
| Insert into the near-square crop profiles | 108 paths and 12 final refits | One full layout passed v20 and all parsers, at n = 456 and side 21.909591132703. [Verification](rectangle_seed_refits/result.json) |

The coupled-seat SAT model lets replacements interact across the board. A candidate seat requires the removal of each original square it overlaps. A successful model has more occupied replacement seats than removed originals. The revised encoding uses shared padding variables and requires a selected replacement to justify each removal. It agreed with exhaustive subset enumeration on 192 synthetic cases, including exact and softened overlaps. [SAT runner](coupled_seats.py)

| Seat models | Number | Result |
|---|---:|---|
| Whole board with explicit copies of original seats | 24 | 24 reached the time limit. [Trial log](coupled_seats/trials.csv) |
| Whole board with shared padding variables | 12 | 12 reached the time limit. [Trial log](coupled_seats_sparse/trials.csv) |
| Regions around three candidate vacancies | 144 | 89 were unsatisfiable and 55 reached the time limit. [Trial log](coupled_seats_regional/trials.csv) |
| Regions with up to 0.018 overlap allowed during screening | 24 | 11 were unsatisfiable and 13 reached the time limit. [Trial log](coupled_seats_soft/trials.csv) |

These results apply to the generated seats and the specified removal budgets.

## Coordinated changes to tight contacts

A sparse least-squares system penalizes first-order changes to tight pair and wall gaps. Its solved directions favor a different separating axis at selected contacts or a broad shear. Each direction was compared with the same tile displacements shuffled among the squares. The pair and wall derivatives matched finite differences to within `1.5e-6` and `2.3e-7` respectively across the three layouts. The runner reuses the shared separating-axis geometry and the Temp 5 refit. [Runner](contact_modes.py)

The first pass tested 147 starts and compressed to the published side. The follow-up tested 255 starts and compressed to 0.0006 below the incumbent before refitting. Each pass included an unperturbed start for all three sizes. Numerical estimates from the screening stages were followed by full layout checks with v20 and all three CSV parsers. [First pass](contact_mode_pilot/result.json) · [Follow-up](contact_mode_near/result.json)

All 35 final layouts passed the parser checks. The best for each size came from the follow-up. Every result was wider than the incumbent.

| n | Best verified side in this search | Excess over incumbent | Starting move |
|---:|---:|---:|---|
| 456 | 21.846702787278 | 0.000035594434 | Shuffled displacements |
| 738 | 27.673175988616 | 0.000134786134 | Coordinated contact move |
| 794 | 28.681151696660 | 0.000044555480 | Unperturbed layout |

## Reproduce the Python runs

Run the modules from the repository root. Use a fresh output directory for each replay. `report` reads the saved experiment outputs and refreshes `results.csv`.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:PYTHONPATH = ((Resolve-Path 'autoresearch/temp1').Path,
                   (Resolve-Path 'autoresearch/temp1/packages').Path,
                   (Resolve-Path 'autoresearch/temp2/regions/.sat').Path) -join ';'
python -B -m autoresearch.temp5.refit autoresearch/temp5/replay_refit --workers 3
python -B -m autoresearch.temp5.junction_scan autoresearch/temp5/replay_junction --workers 2
python -B -m autoresearch.temp5.shifted_donors autoresearch/temp5/replay_shifted --workers 2
python -B -m autoresearch.temp5.local_shift autoresearch/temp5/replay_local_shift --workers 3
python -B -m autoresearch.temp5.stress_donors autoresearch/temp5/replay_stress --workers 2
python -B -m autoresearch.temp5.band_corridors autoresearch/temp5/replay_band_corridors
python -B -m autoresearch.temp5.segmented_bands autoresearch/temp5/replay_segmented_bands
python -B -m autoresearch.temp5.opencl_recombination autoresearch/temp5/replay_gpu --chains 48 --epochs 15 --finalists 6 --workers 3
g++ -std=c++17 -O3 -shared -static autoresearch/temp5/grow_energy.cpp -o autoresearch/temp5/grow_energy.dll
python -B -m autoresearch.temp5.grow_insertions autoresearch/temp5/replay_growth --workers 4
python -B -m autoresearch.temp5.stress_release autoresearch/temp5/replay_stress_release --workers 4
python -B -m autoresearch.temp5.band_alignment autoresearch/temp5/replay_band_alignment.csv
python -B -m autoresearch.temp5.report --workers 3
```

Run the C++ seam search from the repository root with a C++20 compiler and the same Python environment for the joint solvers.

```powershell
g++ -std=c++20 -O3 -Wall -Wextra -I autoresearch/common/cpp autoresearch/temp5/band_seams.cpp -o autoresearch/temp5/band_seams.exe
& autoresearch/temp5/band_seams.exe --check
New-Item -ItemType Directory autoresearch/temp5/replay_seams,autoresearch/temp5/replay_oblique
foreach ($seamTarget in (Import-Csv autoresearch/temp5/targets.csv)) {
    $seamN = $seamTarget.n
    $seamL = $seamTarget.published_side
    & autoresearch/temp5/band_seams.exe submissions/submission_9.csv $seamN $seamL 3.5 `
        "autoresearch/temp5/replay_seams/trials_$seamN.csv" "autoresearch/temp5/replay_seams/seeds_$seamN.txt"
    & autoresearch/temp5/band_seams.exe submissions/submission_9.csv $seamN $seamL 3.5 `
        "autoresearch/temp5/replay_oblique/trials_$seamN.csv" "autoresearch/temp5/replay_oblique/seeds_$seamN.txt" oblique
}
python -B -m autoresearch.temp5.joint_seams autoresearch/temp5/replay_joint_seams --source autoresearch/temp5/replay_seams --workers 4 --seconds 4
python -B -m autoresearch.temp5.seam_exchange autoresearch/temp5/replay_seam_exchange --source autoresearch/temp5/replay_seams --workers 2
python -B -m autoresearch.temp5.joint_seams autoresearch/temp5/replay_joint_seeded --source autoresearch/temp5/replay_seams --retest autoresearch/temp5/replay_joint_seams/trials.csv --workers 2 --seconds 12
python -B -m autoresearch.temp5.seam_refill autoresearch/temp5/replay_seam_refill --axial autoresearch/temp5/replay_seams --oblique autoresearch/temp5/replay_oblique
python -B -m autoresearch.temp5.seam_insertions autoresearch/temp5/replay_seam_insertions --axial autoresearch/temp5/replay_seams --oblique autoresearch/temp5/replay_oblique --workers 2
```

```powershell
python -B -m autoresearch.temp5.rotating_contacts autoresearch/temp5/replay_rotating_contacts --workers 4
g++ -std=c++17 -O3 -Wall -Wextra -shared -static autoresearch/temp5/contact_augmented.cpp -o autoresearch/temp5/contact_augmented.dll
python -B -m autoresearch.temp5.contact_duals autoresearch/temp5/replay_contact_duals --workers 3
python -B -m autoresearch.temp5.angle_envelope autoresearch/temp5/replay_angle_envelope --workers 4
python -B -m autoresearch.temp5.contact_continuation autoresearch/temp5/replay_continuation --workers 3
g++ -std=c++20 -O3 -Wall -Wextra -I autoresearch/common/cpp autoresearch/temp5/corner_lattice.cpp -o autoresearch/temp5/corner_lattice.exe
& autoresearch/temp5/corner_lattice.exe --check
New-Item -ItemType Directory autoresearch/temp5/replay_corner_lattice,autoresearch/temp5/replay_corner_stairs,autoresearch/temp5/replay_corner_upright
foreach ($cornerTarget in (Import-Csv autoresearch/temp5/targets.csv)) {
    $cornerN = $cornerTarget.n
    $cornerL = $cornerTarget.published_side
    & autoresearch/temp5/corner_lattice.exe $cornerN $cornerL 6 `
        "autoresearch/temp5/replay_corner_lattice/trials_$cornerN.csv" "autoresearch/temp5/replay_corner_lattice/seeds_$cornerN.txt"
    & autoresearch/temp5/corner_lattice.exe $cornerN $cornerL 4 `
        "autoresearch/temp5/replay_corner_stairs/trials_$cornerN.csv" "autoresearch/temp5/replay_corner_stairs/seeds_$cornerN.txt" stair
    & autoresearch/temp5/corner_lattice.exe $cornerN $cornerL 4 `
        "autoresearch/temp5/replay_corner_upright/trials_$cornerN.csv" "autoresearch/temp5/replay_corner_upright/seeds_$cornerN.txt" upright
}
python -B -m autoresearch.temp5.seam_insertions autoresearch/temp5/replay_corner_rehardening --axial autoresearch/temp5/replay_corner_lattice --oblique autoresearch/temp5/replay_corner_stairs --include-full --margin .069 --donors 10 --finalists 6 --workers 3
python -B -m autoresearch.temp5.seam_insertions autoresearch/temp5/replay_upright_rehardening --axial autoresearch/temp5/replay_corner_upright --oblique autoresearch/temp5/replay_corner_upright --include-full --margin .069 --donors 9 --finalists 6 --workers 3
```

```powershell
foreach ($construction in 'two_lattices','fault_chain','fractional_composition') {
    g++ -std=c++20 -O3 -Wall -Wextra -I autoresearch/common/cpp "autoresearch/temp5/$construction.cpp" -o "autoresearch/temp5/$construction.exe"
    & "autoresearch/temp5/$construction.exe" --check
}
New-Item -ItemType Directory autoresearch/temp5/replay_two_lattices,autoresearch/temp5/replay_fault_chain,autoresearch/temp5/replay_fractional
foreach ($faultTarget in (Import-Csv autoresearch/temp5/targets.csv)) {
    $faultN = $faultTarget.n
    $faultSide = $faultTarget.published_side
    $faultStride = if ($faultN -eq 367) { 3 } else { 2 }
    & autoresearch/temp5/two_lattices.exe $faultN $faultSide 4 `
        "autoresearch/temp5/replay_two_lattices/trials_$faultN.csv" "autoresearch/temp5/replay_two_lattices/seeds_$faultN.txt"
    & autoresearch/temp5/fault_chain.exe submissions/submission_9.csv $faultN $faultSide $faultStride `
        "autoresearch/temp5/replay_fault_chain/catalogue_$faultN.csv" "autoresearch/temp5/replay_fault_chain/seeds_$faultN.txt" `
        "autoresearch/temp5/replay_fault_chain/chain_$faultN.csv"
    & autoresearch/temp5/fractional_composition.exe submissions/submission_9.csv $faultN $faultSide 3 `
        "autoresearch/temp5/replay_fractional/seeds_$faultN.txt" "autoresearch/temp5/replay_fractional/pieces_$faultN.csv" `
        "autoresearch/temp5/replay_fractional/summary_$faultN.csv"
}
python -B -m autoresearch.temp5.two_lattice_joint autoresearch/temp5/replay_two_lattice_joint --source autoresearch/temp5/replay_two_lattices --workers 3
python -B -m autoresearch.temp5.fault_rearrange autoresearch/temp5/replay_fault_rearrange --source autoresearch/temp5/replay_fault_chain
python -B -m autoresearch.temp5.verify_rectangles autoresearch/temp5/replay_fault_chain autoresearch/temp5/replay_fractional
```

```powershell
foreach ($contactMethod in 'insertion_augmented','aspect_contacts','contact_ejections') {
    g++ -std=c++17 -O3 -Wall -Wextra -I autoresearch/common/cpp -shared -static `
        "autoresearch/temp5/$contactMethod.cpp" -o "autoresearch/temp5/$contactMethod.dll"
}
python -B -m autoresearch.temp5.insertion_capacity autoresearch/temp5/replay_capacity --centers 3 --workers 3
python -B -m autoresearch.temp5.insertion_capacity autoresearch/temp5/replay_augmented --method augmented --centers 2 --workers 3
python -B -m autoresearch.temp5.insertion_capacity autoresearch/temp5/replay_incumbent --existing --centers 3 --workers 3
python -B -m autoresearch.temp5.insertion_capacity autoresearch/temp5/replay_incumbent --hard-check --workers 2
python -B -m autoresearch.temp5.aspect_continuation autoresearch/temp5/replay_aspect --workers 3 --anchors 2 --finalists 2
python -B -m autoresearch.temp5.contact_ejections autoresearch/temp5/replay_ejections --workers 3 --width 6 --depth 5 --slacks 0 .006 .010
python -B -m autoresearch.temp5.contact_ejections autoresearch/temp5/replay_ejection_pairs --workers 3 --width 3 --depth 2 --pair-depth 1 --step 2.5 --slacks 0 .010
python -B -m autoresearch.temp5.coupled_ejections autoresearch/temp5/replay_coupled --workers 3
python -B -m autoresearch.temp5.coupled_ejections autoresearch/temp5/replay_coupled_wide --workers 3 --seeds 2 --slacks 0 .009 --levels 16 48 110 225 450 850 --finalists 1
python -B -m autoresearch.temp5.sparse_relief autoresearch/temp5/replay_sparse_relief --workers 2
```

The Hopper and band growth need NumPy 2.2.6, Numba 0.61.2, llvmlite 0.44.0, and the pinned HiGHS Python wheel. Ross Wade’s unchanged dataset modules are read from `temp1/public/refresh/rosswade`. [HiGHS requirement](../common/highspy-windows.txt)

```powershell
python -B -m pip install --no-deps --only-binary=:all: --target autoresearch/temp5/hop_deps numba==0.61.2 llvmlite==0.44.0
python -B -m pip install --no-deps --only-binary=:all: --require-hashes --target autoresearch/temp5/hop_deps -r autoresearch/common/highspy-windows.txt
$env:PYTHONPATH = $env:PYTHONPATH + ';' + (Resolve-Path 'autoresearch/temp5/hop_deps').Path
$env:NUMBA_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:NUMBA_CACHE_DIR = (Join-Path $PWD 'autoresearch/temp5/hop_numba_cache')
python -B -m autoresearch.temp5.wade_hopper autoresearch/temp5/replay_wade_hopper --workers 3 --seconds 40 --layouts 2 --removals 10 --keep-deletions 1 --portfolios autoresearch/temp5/public_refresh/hopper_latest.csv autoresearch/temp5/public_refresh/boxed_in_fresh.csv autoresearch/temp5/public_refresh/mapping_fresh.csv autoresearch/temp5/public_refresh/verified_lab_fresh.csv
python -B -m autoresearch.temp5.wade_hopper autoresearch/temp5/replay_wade_followup --sizes 794 --workers 3 --seconds 75 --layouts 0 --removals 10 --keep-deletions 1 --offsets 1 --deletion-repeats 3 --seed 441800
python -B -m autoresearch.temp5.band_growth autoresearch/temp5/replay_band_growth --workers 2 --radius 9 --per-depth 2 --axial 100 --diagonal 18
python -B -m autoresearch.temp5.contact_ejections autoresearch/temp5/replay_refreshed_ejections --sizes 738 --seed-roots autoresearch/temp5/refreshed_fault --workers 2 --width 6 --depth 4 --pair-depth 1 --step 2.5 --slacks 0 .006 .010
```

```powershell
g++ -std=c++17 -O3 -Wall -Wextra -shared -static autoresearch/common/cpp/pressure.cpp -o autoresearch/temp5/rectangle_pressure.dll
g++ -std=c++20 -O3 -Wall -Wextra -I autoresearch/common/cpp autoresearch/temp5/fractional_composition.cpp -o autoresearch/temp5/fractional_rectangle.exe
g++ -std=c++17 -O3 -Wall -Wextra -I autoresearch/common/cpp autoresearch/temp5/rectangle_crops.cpp -o autoresearch/temp5/rectangle_crops.exe
python -B -m autoresearch.temp5.rectangle_continuation autoresearch/temp5/replay_rectangle --workers 3 --openings .26 .58 --iterations 135 --sites 2 --finalists 2
python -B -m autoresearch.temp5.rectangle_continuation autoresearch/temp5/replay_rectangle_seeds --workers 3 --seed-crops autoresearch/temp5/rectangle_crops autoresearch/temp5/rectangle_composition --crop-limit 9 --iterations 170 --sites 2 --finalists 2
python -B -m autoresearch.temp5.coupled_seats autoresearch/temp5/replay_coupled_seats --workers 2 --limit 4600 --seconds 10 --budgets 4 8 14 --slacks 0
python -B -m autoresearch.temp5.coupled_seats autoresearch/temp5/replay_regional_seats --workers 2 --limit 5200 --seconds 3 --budgets 4 8 14 --slacks 0 .006 --radii 3.2 4.7 --anchors 3
python -B -m autoresearch.temp5.coupled_seats autoresearch/temp5/replay_soft_seats --workers 3 --limit 5200 --seconds 3 --budgets 4 8 14 --slacks 0 --radii 4.7 --anchors 2 --soft .018
python -B -m autoresearch.temp5.contact_modes autoresearch/temp5/replay_contact_modes --workers 3
python -B -m autoresearch.temp5.contact_modes autoresearch/temp5/replay_contact_modes_near --sizes 456 738 794 --workers 3 --pivots 11 --iterations 520 --finalists 2 --near
```

The diagonal weld uses the matching header and exact separating-axis tests. Its recorded n = 367 replay uses the public n = 261 donor in the Hopper portfolio. [Construction and counts](../temp5_records.md#diagonal-weld-replay-and-transfer)

```powershell
$weldReplay = 'autoresearch/temp5/replay_weld'
New-Item -ItemType Directory -Force "$weldReplay/warm_367" | Out-Null
g++ -std=c++20 -O3 -Wall -Wextra -I autoresearch/common/cpp autoresearch/temp5/diagonal_weld.cpp -o "$weldReplay/weld.exe"
& "$weldReplay/weld.exe" --check
& "$weldReplay/weld.exe" autoresearch/temp5/public_refresh/hopper_latest.csv 367 19.678 0 "$weldReplay/warm_367/rows_367.txt" 1 1 0 261 0
python -B -m autoresearch.temp5.weld_check $weldReplay autoresearch/temp5/replay_weld_verification --sizes 367
```

The matching-completion experiments use the saved weld recipes and the existing contact-event generator. [Results and controls](../temp5_records.md#moving-blockers-in-the-repaired-weld)

```powershell
python -B -m autoresearch.temp5.weld_completion autoresearch/temp5/replay_weld_completion --workers 3 --recipes 4 --slacks 0 .003 .012 --offsets 0 .006
python -B -m autoresearch.temp5.weld_completion autoresearch/temp5/replay_weld_pairs --workers 3 --recipes 2 --slacks 0 .012 --offsets 0 .006 --exceptions 8
python -B -m autoresearch.temp5.weld_completion autoresearch/temp5/replay_weld_contacts --workers 3 --recipes 1 --slacks .003 .012 --offsets 0 .006 --exceptions 3 --contacts
```

The adaptive row runner fills around fixed tilted squares and tests regional exchanges with a complete one-short starting layout. [Experiment counts and results](../temp5_records.md#independent-upright-rows-around-tilted-corner-patches)

```powershell
g++ -std=c++20 -O3 -Wall -Wextra -I autoresearch/common/cpp autoresearch/temp5/adaptive_rows.cpp -o autoresearch/temp5/adaptive_rows.exe
& 'autoresearch/temp5/adaptive_rows.exe' --check
$rowReplay = 'autoresearch/temp5/replay_adaptive_rows'
$rowExchangeReplay = 'autoresearch/temp5/replay_adaptive_exchange'
python -B -m autoresearch.temp5.adaptive_rows_seeds prepare $rowReplay --limit 24 --donors 4 --offsets 0 .006
python -B -m autoresearch.temp5.adaptive_rows_seeds prepare $rowExchangeReplay --limit 4 --donors 1 --offsets 0 .006 --exchange
foreach ($rowN in 456,738,794) {
    & 'autoresearch/temp5/adaptive_rows.exe' "$rowReplay/skeletons_$rowN.txt" "$rowReplay/trials_$rowN.csv" "$rowReplay/seeds_$rowN.txt" .003 24
    & 'autoresearch/temp5/adaptive_rows.exe' "$rowExchangeReplay/skeletons_$rowN.txt" "$rowExchangeReplay/trials_$rowN.csv" "$rowExchangeReplay/seeds_$rowN.txt" .012 --exchange 1.18
}
python -B -m autoresearch.temp5.adaptive_rows_seeds verify $rowExchangeReplay autoresearch/temp5/replay_adaptive_checks --limit 3
```

The filled-band runner searches a fixed side and verifies its best distinct layouts after opening the analytic contacts. [Source credits and experimental results](../temp5_records.md#filled-end-l-frames-and-the-n--456-contact-paths)

```powershell
$bandReplay = 'autoresearch/temp5/replay_filled_bands'
New-Item -ItemType Directory -Force $bandReplay | Out-Null
g++ -std=c++20 -O3 -Wall -Wextra -I autoresearch/common/cpp autoresearch/temp5/filled_bands.cpp -o "$bandReplay/filled_bands.exe"
& "$bandReplay/filled_bands.exe" --check
& "$bandReplay/filled_bands.exe" 456 21.834215586871 128 "$bandReplay/trials_456.csv" "$bandReplay/seeds_456.txt" --seam
& "$bandReplay/filled_bands.exe" 738 27.656968073001 128 "$bandReplay/trials_738.csv" "$bandReplay/seeds_738.txt" --seam
& "$bandReplay/filled_bands.exe" 794 28.666981266916 128 "$bandReplay/trials_794.csv" "$bandReplay/seeds_794.txt" --seam
python -B -m autoresearch.temp5.filled_bands_verify autoresearch/temp5/replay_filled_band_checks $bandReplay --limit 2
```

The temporary-size searches use the shared unit-square pressure kernel for the final compaction and verification. The new native objective supplies the side-length gradient during the temporary stages. [Results and controls](../temp5_records.md#temporary-square-sizes-at-fixed-total-area)

```powershell
g++ -std=c++20 -O3 -Wall -Wextra -shared -static autoresearch/temp5/size_pressure.cpp -o autoresearch/temp5/size_pressure.dll
python -B -m autoresearch.temp5.balanced_sizes autoresearch/temp5/replay_balanced_sizes --seeds 5 --workers 3 --iterations 125 --finalists 1
python -B -m autoresearch.temp5.balanced_sizes autoresearch/temp5/replay_balanced_late --seeds 7 --workers 3 --iterations 105 --families balanced unit --finalists 2 --late
python -B -m autoresearch.temp5.balanced_growth autoresearch/temp5/replay_balanced_growth --sites 4 --workers 2 --iterations 125
```

The local graft search uses the shared matcher to exchange a rigid piece of a donor with part of a host. The repair stage reuses the shared pressure and contact LP. [Trial counts and local repair results](../temp5_records.md#rigid-local-grafts)

```powershell
$graftReplay = 'autoresearch/temp5/replay_grafts'
python -B -m autoresearch.temp5.graft_augment_seeds prepare $graftReplay
g++ -std=c++20 -O3 -Wall -Wextra -I autoresearch/common/cpp autoresearch/temp5/graft_augment.cpp -o "$graftReplay/graft_augment.exe"
& "$graftReplay/graft_augment.exe" --check
$graftBoxes = @{456=21.834216886871; 738=27.656969373001; 794=28.666982566916}
foreach ($graftN in 456,738,794) {
    & "$graftReplay/graft_augment.exe" $graftN $graftBoxes[$graftN] 620000 .22 (960183+$graftN) "$graftReplay/hosts_$graftN.txt" "$graftReplay/anchors_$graftN.txt" "$graftReplay/donors_$graftN.txt" "$graftReplay/rows_$graftN.txt" "$graftReplay/offers_$graftN.csv" --align
}
python -B -m autoresearch.temp5.graft_augment_seeds verify autoresearch/temp5/replay_graft_audit $graftReplay
python -B -m autoresearch.temp5.graft_augment_fit $graftReplay autoresearch/temp5/replay_graft_repairs --limit 5 --workers 2 --deep 3
```

The contact removal runner searches for small sets of squares whose removal lets the other centers fit at their original angles. It tests shortening each dimension separately and both together, then compares local reseating around the chosen squares with a random control of the same size.

```powershell
python -B -m autoresearch.temp5.contact_removals autoresearch/temp5/replay_contact_removals --workers 3 --variants 2 --seconds 9 --deep 2
python -B -m autoresearch.temp5.contact_conflicts autoresearch/temp5/replay_contact_conflicts --workers 3 --rounds 32 --breadth 6 --seconds 1.5
```

The rounded-corner search compares temporary corner rounding with a square of the same area and a control that leaves the existing squares at full size. The last stage gives every tile a side of one and restores its square corners. [Results and controls](../temp5_records.md#temporarily-rounding-square-corners)

```powershell
g++ -std=c++20 -O3 -Wall -Wextra -shared -static autoresearch/temp5/rounded_pressure.cpp -o autoresearch/temp5/rounded_pressure.dll
python -B -m autoresearch.temp5.rounded_search autoresearch/temp5/replay_rounded_pilot --seeds 5 --workers 3 --finalists 2
python -B -m autoresearch.temp5.rounded_search autoresearch/temp5/replay_rounded_late --sources full --late --seeds 8 --workers 3 --iterations 95 --finalists 2
```

The public refresh audits downloaded coordinate files with the pinned verifier and measures how closely their geometry matches Submission 9. The follow-up tests donors in the published size sequence and then grows a verified border around the n = 684 layout. [Source versions, work counts and outcomes](../temp5_records.md#december-10-public-coordinate-refresh)

```powershell
$portfolioFiles = @(Get-ChildItem 'autoresearch/temp5/dec10_public' -Filter '*.download' | ForEach-Object {$_.FullName})
python -B -m autoresearch.temp5.audit_portfolios autoresearch/temp5/replay_dec10_portfolios @portfolioFiles --workers 3
python -B -m autoresearch.temp5.band_growth autoresearch/temp5/replay_dec10_family_growth --portfolio autoresearch/temp5/dec10_public/evgen.download --sizes 738 794 --family-deficit 18 --radius 1 --per-depth 3 --axial 72 --diagonal 16 --keep 3 --finalists 6 --workers 3
python -B -m autoresearch.temp5.family_border autoresearch/temp5/dec10_public/evgen.download autoresearch/temp5/replay_dec10_family_border --n 738 --donor 684 --limit 4
$borderSeeds = @(Get-ChildItem 'autoresearch/temp5/replay_dec10_family_border' -Directory | Where-Object { Test-Path (Join-Path $_.FullName 'seeds_738.txt') } | ForEach-Object {$_.FullName})
python -B -m autoresearch.temp5.contact_ejections autoresearch/temp5/replay_dec10_family_insertions --sizes 738 --seed-roots @borderSeeds --slacks 0 0.006 --step 2.5 --depth 3 --width 5 --pair-depth 1 --workers 3
```

The perimeter graft search docks long corner patches against the walls. The saved inputs also include the one-short n = 738 border constructions. The reweighting pass chooses among maximum-count layouts to reduce residual overlap before the shared refit. [Measured work and verification](../temp5_records.md#perimeter-grafts-with-weighted-seam-selection)

```powershell
g++ -std=c++20 -O3 -Wall -Wextra -I autoresearch/common/cpp autoresearch/temp5/graft_augment.cpp -o autoresearch/temp5/graft_perimeter.exe
& 'autoresearch/temp5/graft_perimeter.exe' --check
$perimeterSide = @{456=21.834216886871; 738=27.656969373001; 794=28.666982566916}
$perimeterInputs = 'autoresearch/temp5/perimeter_inputs'
$perimeterOutput = 'autoresearch/temp5/replay_perimeter'
New-Item -ItemType Directory $perimeterOutput | Out-Null
foreach ($perimeterN in 456,738,794) {
    & 'autoresearch/temp5/graft_perimeter.exe' $perimeterN $perimeterSide[$perimeterN] 165000 .185 (974133+$perimeterN) "$perimeterInputs/hosts_$perimeterN.txt" "$perimeterInputs/anchors_$perimeterN.txt" "$perimeterInputs/donors_$perimeterN.txt" "$perimeterOutput/rows_$perimeterN.txt" "$perimeterOutput/offers_$perimeterN.csv" --perimeter
}
python -B -m autoresearch.temp5.perimeter_reselect $perimeterInputs $perimeterOutput autoresearch/temp5/replay_perimeter_weighted --extra-allowance 0 .01 .026
python -B -m autoresearch.temp5.graft_augment_fit autoresearch/temp5/replay_perimeter_weighted autoresearch/temp5/replay_perimeter_repairs --limit 8 --deep 3 --workers 3
```

In the shear searches, the box or the tiles temporarily become parallelograms. The alternate experiments share seed selection, controls, and final verification. [Controls and results](../temp5_records.md#temporary-shear-in-the-container-and-the-tiles)

```powershell
g++ -std=c++20 -O3 -Wall -Wextra -shared -static autoresearch/temp5/shear_pressure.cpp -o autoresearch/temp5/shear_pressure.dll
g++ -std=c++20 -O3 -Wall -Wextra -shared -static autoresearch/temp5/tile_shear_pressure.cpp -o autoresearch/temp5/tile_shear_pressure.dll
python -B -m autoresearch.temp5.shear_search autoresearch/temp5/replay_shear_pilot --seeds 6 --iterations 100 --workers 3
python -B -m autoresearch.temp5.shear_search autoresearch/temp5/replay_shear_late --sources full --late --seeds 8 --iterations 110 --workers 2
python -B -m autoresearch.temp5.tile_shear_search autoresearch/temp5/replay_tile_shear_pilot --seeds 5 --iterations 90 --workers 3
```

In the periodic search, tiles can move across opposite faces before the walls return. The companion cut runs enumerate legal rigid cores and refill their boundary space with upright rows. [Methods and measured work](../temp5_records.md#periodic-starting-points-and-wall-closure)

```powershell
g++ -std=c++20 -O3 -Wall -Wextra -shared -static autoresearch/temp5/periodic_pressure.cpp -o autoresearch/temp5/periodic_pressure.dll
python -B -m autoresearch.temp5.periodic_search autoresearch/temp5/replay_periodic --seeds 3 --lattices 4 --iterations 90 --workers 3
$periodicCrops = 'autoresearch/temp5/replay_periodic_crops'
$periodicCuts = 'autoresearch/temp5/replay_periodic_cut_bounds'
python -B -m autoresearch.temp5.periodic_crops $periodicCrops --orientations 5 --phases 2
python -B -m autoresearch.temp5.periodic_cut_bounds $periodicCuts
foreach ($periodicN in 456,738,794) {
    & 'autoresearch/temp5/adaptive_rows.exe' "$periodicCrops/skeletons_$periodicN.txt" "$periodicCrops/trials_$periodicN.csv" "$periodicCrops/seeds_$periodicN.txt" .015 27
    & 'autoresearch/temp5/adaptive_rows.exe' "$periodicCuts/skeletons_$periodicN.txt" "$periodicCuts/trials_$periodicN.csv" "$periodicCuts/seeds_$periodicN.txt" .010 39
}
$periodicBest = 'autoresearch/temp5/periodic_pilot/closest_738_incumbent_0_torus_refit.csv'
$periodicStaged = 'autoresearch/temp5/periodic_pilot/closest_738_incumbent_2_staged_refit.csv'
python -B -m autoresearch.temp5.wade_hopper autoresearch/temp5/replay_periodic_hopper --sizes 738 --seed-files $periodicBest $periodicStaged autoresearch/temp5/incumbent.csv --seconds 48 --modes plain wide --removals 0 --workers 3
python -B -m autoresearch.temp5.contact_continuation autoresearch/temp5/replay_periodic_contact_refits --sizes 738 --seed-files $periodicBest $periodicStaged --workers 2 --junctions 5 --finalists 6
```

The recombination passes align complete layouts and choose a position and angle for every matched tile. They use the local PySAT package and the shared repair runner. [Methods and measured work](../temp5_records.md#recombining-complete-packings)

```powershell
$env:PYTHONPATH = $env:PYTHONPATH + ';' + (Resolve-Path 'autoresearch/temp2/regions/.sat').Path
$binarySplice = 'autoresearch/temp5/replay_binary_splice'
$pathSplice = 'autoresearch/temp5/replay_path_splice'
$detourSplice = 'autoresearch/temp5/replay_path_detours'
$reselectedSplice = 'autoresearch/temp5/replay_path_reselected'
python -B -m autoresearch.temp5.binary_splice $binarySplice --recipes 105 --alignments 3 --keep 10
python -B -m autoresearch.temp5.graft_augment_fit $binarySplice autoresearch/temp5/replay_binary_splice_repairs --limit 14 --deep 3 --workers 3
python -B -m autoresearch.temp5.path_splice $pathSplice --sizes 738 --recipes 32 --alignments 2 --keep 12
python -B -m autoresearch.temp5.graft_augment_fit $pathSplice autoresearch/temp5/replay_path_splice_repairs --sizes 738 --limit 10 --deep 4 --workers 2
python -B -m autoresearch.temp5.path_splice $detourSplice --sizes 738 --recipes 36 --alignments 2 --keep 12 --detour .105 --budget 900
python -B -m autoresearch.temp5.graft_augment_fit $detourSplice autoresearch/temp5/replay_path_detour_repairs --sizes 738 --limit 8 --deep 4 --workers 2
python -B -m autoresearch.temp5.path_splice_reselect $detourSplice $reselectedSplice --sweeps 6
python -B -m autoresearch.temp5.graft_augment_fit $reselectedSplice autoresearch/temp5/replay_path_reselected_repairs --sizes 738 --limit 8 --deep 4 --workers 3
```

The insertion model uses the shared separating-axis geometry to move tiles around a gap and measures how large an additional square can fit. Its second objective fixes the new square at unit size and minimizes how much neighboring tiles must temporarily shrink before a full refit. [Methods and measured work](../temp5_records.md#local-insertion-with-mixed-integer-optimization)

```powershell
python -B -m autoresearch.temp5.insertion_disjunction autoresearch/temp5/replay_insertion_disjunction --sites 4 --seconds 5 --workers 3
python -B -m autoresearch.temp5.insertion_disjunction autoresearch/temp5/replay_insertion_angles --sites 3 --angles --seconds 6 --workers 3
python -B -m autoresearch.temp5.insertion_disjunction autoresearch/temp5/replay_insertion_wide --profiles 3 4 --sites 3 --angles --seconds 7 --finalists 2 --tune 10 --margins 0 .028 --workers 3
python -B -m autoresearch.temp5.insertion_disjunction autoresearch/temp5/replay_insertion_shrink --profiles 0 3 --sites 3 --angles --helpers 2 --seconds 6 --finalists 2 --margins 0 .032 --workers 3
```

Profiles 5 through 7 let strips of squares translate together. The final profile splits each strip into two segments, and `--fixed-outer` preserves the incumbent separation axis between rigid tiles beyond the specified distance from the gap. The deletion runner reuses the Hopper dependencies set above. [Methods and measured work](../temp5_records.md#moving-strips-and-testing-deletion-donors)

```powershell
python -B -m autoresearch.temp5.insertion_disjunction autoresearch/temp5/replay_bands_clearance --sites 2 --profiles 5 6 --band-turns 0 45 90 135 --fixed-outer 2.75 --seconds 3 --finalists 3 --workers 4
python -B -m autoresearch.temp5.insertion_disjunction autoresearch/temp5/replay_bands_segmented --sites 1 --profiles 7 --band-turns 0 45 90 135 --fixed-outer 2.85 --seconds 6 --angles --finalists 2 --tune 11 --margins 0 .022 --workers 4
$bandDonors = @('autoresearch/temp5/weld_verification/partial_738.csv') + @(1..3 | ForEach-Object { "autoresearch/temp5/dec10_family_border/border_$_/partial_738.csv" })
python -B -m autoresearch.temp5.insertion_disjunction autoresearch/temp5/replay_bands_more_donors --sizes 738 --only-extra --extra-donors @bandDonors --sites 2 --profiles 5 7 --band-turns 0 90 --fixed-outer 2.85 --seconds 4 --finalists 4 --margins 0 .025 --workers 4
$periodicDonors = @('autoresearch/temp5/periodic_hopper/closest_738_201269.csv','autoresearch/temp5/periodic_hopper/closest_738_201271.csv')
python -B -m autoresearch.temp5.deletion_donors autoresearch/temp5/replay_periodic_deletions --removals 16 --refits 4 --workers 4 --sources @periodicDonors
```

The continuation saves the checked partial geometry at every stage and sends feasible starts directly to HiGHS. The transfer runner restores the original small tile to unit size, tests placing the smaller tile elsewhere, and saves the stopped geometry for subsequent rounds. It accepts a staged continuation checkpoint via `--stage` or the final geometry from an earlier transfer. Use the same pinned `highspy` wheel as the Hopper setup above. [Methods and measured work](../temp5_records.md#continuing-and-transferring-partial-insertions)

```powershell
$tracks = 'autoresearch/temp5/replay_insertion_tracks'
$directTransfers = 'autoresearch/temp5/replay_transfer_exact'
python -B -m autoresearch.temp5.insertion_tracks $tracks --seeds 5 --beam 3 --rounds 4 --finalists 3 --seconds 3 --workers 4
python -B -m autoresearch.temp5.insertion_tracks autoresearch/temp5/replay_tracks_growth --sizes 456 794 --seeds 4 --beam 3 --rounds 3 --finalists 2 --seconds 3 --growth-only --workers 2
python -B -m autoresearch.temp5.insertion_transfer $tracks autoresearch/temp5/replay_transfer_continuous --stage 4 --seeds 2 --pivots 3 --workers 4
python -B -m autoresearch.temp5.insertion_transfer $tracks autoresearch/temp5/replay_transfer_local --stage 4 --seeds 2 --pivots 4 --modes 5 --seconds 6 --workers 2
python -B -m autoresearch.temp5.insertion_transfer $tracks $directTransfers --stage 4 --seeds 3 --pivots 4 --modes 3 4 --seconds 5 --workers 4
python -B -m autoresearch.temp5.insertion_transfer $directTransfers autoresearch/temp5/replay_transfer_followup --sizes 794 --seeds 3 --pivots 6 --modes 3 4 --seconds 6 --finalists 4 --workers 4
python -B -m autoresearch.temp5.insertion_transfer $directTransfers autoresearch/temp5/replay_transfer_relocated --sizes 456 794 --seeds 3 --pivots 8 --modes 3 4 --move-away .85 --seconds 6 --finalists 3 --workers 4
```

Rigid-group compression applies shared translations and rotations to graph-based groups of neighboring squares before splitting each group. The optional native extension relaxes selected seam contacts during intermediate stages. All final fits use the shared unit-square pressure and the three v20 parser routes. [Methods and measured work](../temp5_records.md#rigid-groups-in-complete-packings)

```powershell
g++ -std=c++17 -O3 -Wall -Wextra -shared -static autoresearch/temp5/rigid_seams.cpp -o autoresearch/temp5/rigid_seams.dll
$rigidSeeds = @('autoresearch/temp5/graft_polished_repairs/closest_456_refit_3.csv','autoresearch/temp5/periodic_hopper/closest_738_201269.csv','autoresearch/temp5/wade_hopper_followup/closest_794_441803.csv')
python -B -m autoresearch.temp5.rigid_pressure autoresearch/temp5/replay_rigid_pressure --seeds @rigidSeeds --blocks 14 27 --amplitudes 0 .075 .17 --recipes 2 --iterations 110 --finalists 3 --workers 4 --controls
python -B -m autoresearch.temp5.rigid_pressure autoresearch/temp5/replay_rigid_seams --seeds @rigidSeeds --blocks 10 24 --amplitudes .05 .14 --recipes 2 --seam-depth .09 .18 --iterations 125 --finalists 4 --workers 4
python -B -m autoresearch.temp5.rigid_pressure autoresearch/temp5/replay_rigid_reflected --seeds @rigidSeeds --blocks 14 29 --amplitudes .02 .14 --recipes 2 --seam-depth .20 --iterations 125 --finalists 4 --workers 2 --reflect
$reflectedSeeds = @($rigidSeeds[0],$rigidSeeds[2])
python -B -m autoresearch.temp5.rigid_pressure autoresearch/temp5/replay_rigid_reflected_warm --sizes 456 794 --seeds @reflectedSeeds --blocks 14 29 --amplitudes .03 .13 --recipes 2 --seam-depth .19 --margin .24 --iterations 180 --finalists 4 --workers 4 --reflect
$rigidHop = 'autoresearch/temp5/replay_rigid_hopper'
python -B -m autoresearch.temp5.wade_hopper $rigidHop --sizes 738 --seed-files autoresearch/temp5/rigid_pressure_seams/closest_738_24_near.csv autoresearch/temp5/periodic_hopper/closest_738_201269.csv --removals 0 --workers 4 --seconds 65 --modes plain wide --seed 907411
python -B -m autoresearch.temp5.wade_hopper autoresearch/temp5/replay_rigid_hopper_long --sizes 738 --seed-files autoresearch/temp5/rigid_pressure_hopper/closest_738_907412.csv autoresearch/temp5/rigid_pressure_hopper/closest_738_907413.csv --removals 0 --workers 4 --seconds 90 --modes plain wide --seed 907690
```

The contact-switch search changes one to three separating axes at neighboring contacts. It solves the translations exactly for each set of angles and can carry the simplex basis forward on consecutive fits within a stage. The optional warm solver uses the pinned HiGHS dependency from the Hopper setup above. [Methods and measured work](../temp5_records.md#switching-nearby-contacts-together)

```powershell
$junctionSeed = 'autoresearch/temp5/rigid_pressure_hopper_long/closest_738_907692.csv'
python -B -m autoresearch.temp5.junction_switches autoresearch/temp5/replay_junction_switches_738 --sizes 738 --seeds $junctionSeed --junctions 4 --depth 2 --iterations 7 --finalists 4 --workers 4
python -B -m autoresearch.temp5.junction_switches autoresearch/temp5/replay_junction_switches_warm --sizes 456 738 794 --seeds $junctionSeed --junctions 3 --depth 1 --iterations 7 --finalists 3 --workers 2 --warm
python -B -m autoresearch.temp5.junction_switches autoresearch/temp5/replay_junction_fixed_frame --sizes 738 --seeds $junctionSeed --junctions 3 --depth 1 --iterations 5 --profiles 0 --finalists 2 --workers 2 --warm
python -B -m autoresearch.temp5.wade_hopper autoresearch/temp5/replay_junction_hopper --sizes 738 --seed-files autoresearch/temp5/junction_switches_warm/closest_738_78_lp.csv --removals 0 --workers 2 --seconds 48 --modes plain wide --seed 321009
python -B -m autoresearch.temp5.junction_switches autoresearch/temp5/replay_junction_final_angles --only-seeds --angle-only --sizes 738 --seeds autoresearch/temp5/junction_switches_hopper/closest_738_321010.csv autoresearch/temp5/junction_switches_hopper/closest_738_321011.csv --iterations 12 --finalists 4 --workers 2 --warm
```

The whole-row mixed-integer search detects nearly contacting chains. It can translate each row as a block or share horizontal and vertical displacements independently. Its full-packing mode optimizes the outer side with every tile kept at unit size. The runner uses the same HiGHS dependency as the warm contact solver above. [Methods and measured work](../temp5_records.md#sliding-whole-rows-and-columns)

```powershell
$weld738 = 'autoresearch/temp5/weld_verification/partial_738.csv'
$full738 = 'autoresearch/temp5/junction_switches_hopper/closest_738_321010.csv'
$rowStarts = @('autoresearch/temp5/insertion_tracks_pilot/poses_04.npz','autoresearch/temp5/long_rows_pilot/partial_witnesses.npz','autoresearch/temp5/insertion_transfer_followup/poses.npz')
$row738 = @('autoresearch/temp5/long_rows_pilot/partial_witnesses.npz','autoresearch/temp5/long_rows_crossed/partial_witnesses.npz')
python -B -m autoresearch.temp5.long_rows autoresearch/temp5/replay_long_rows --extra-donors $weld738 --sites 2 --axes 0 90 --segments 5 11 --seconds 6 --finalists 3 --workers 4
python -B -m autoresearch.temp5.long_rows autoresearch/temp5/replay_rows_crossed --crossed --sites 3 --extra-donors $weld738 --segments 6 13 --profiles 1 --angles --seconds 6 --finalists 3 --workers 4
python -B -m autoresearch.temp5.long_rows autoresearch/temp5/replay_rows_checkpoint --crossed --sites 2 --checkpoints @rowStarts --segments 6 13 --profiles 0 1 --angles --seconds 7 --finalists 3 --workers 4
python -B -m autoresearch.temp5.long_rows autoresearch/temp5/replay_rows_far_pocket --crossed --far-pocket --sites 2 --checkpoints @rowStarts --segments 6 13 --profiles 0 1 --angles --seconds 7 --finalists 3 --workers 2
python -B -m autoresearch.temp5.long_rows autoresearch/temp5/replay_rows_n738_clearance --sizes 738 --crossed --sites 2 --checkpoints @row738 --segments 6 13 --profiles 0 1 --angles --seconds 8 --finalists 3 --workers 2 --gap 3e-10
python -B -m autoresearch.temp5.long_rows autoresearch/temp5/replay_rows_box --full --crossed --extra-donors $full738 --sites 1 --segments 6 13 --profiles 0 --seconds 8 --finalists 2 --workers 2
python -B -m autoresearch.temp5.long_rows autoresearch/temp5/replay_rows_precise --full --crossed --sizes 738 --extra-donors $full738 --sites 2 --segments 6 13 --profiles 0 --angles --seconds 8 --finalists 2 --workers 2 --gap 3e-10
```

The group search hides the shortage in a cluster of temporarily smaller squares. It tests a common side and independent sides, then restores every tile to unit size. The native area-restoration runner compares keeping fixed relative deficits with reallocating the same deficit across the group. [Methods and measured work](../temp5_records.md#resizing-groups-around-one-or-two-gaps)

```powershell
$groupStarts = @('autoresearch/temp5/long_rows_checkpoint_fixed/partial_witnesses.npz','autoresearch/temp5/long_rows_n738_clearance/partial_witnesses.npz')
$groupRuns = @('autoresearch/temp5/group_growth_pilot','autoresearch/temp5/group_growth_rebalance')
python -B -m autoresearch.temp5.group_growth autoresearch/temp5/replay_group_growth --checkpoints @groupStarts --sites 2 --groups 4 8 14 --profiles 0 1 --seconds 7 --workers 4
python -B -m autoresearch.temp5.group_growth autoresearch/temp5/replay_group_rebalance --rebalance autoresearch/temp5/group_growth_pilot --sites 4 --profiles 0 1 --seconds 8 --finalists 4 --workers 4
python -B -m autoresearch.temp5.group_growth autoresearch/temp5/replay_group_small --sites 2 --groups 2 3 --profiles 0 1 --seconds 6 --finalists 4 --workers 4
python -B -m autoresearch.temp5.group_growth autoresearch/temp5/replay_group_two_pockets --checkpoints @groupStarts --sites 2 --groups 4 8 --profiles 0 1 --two-pockets --free-sizes --seconds 7 --finalists 4 --workers 4
python -B -m autoresearch.temp5.group_growth autoresearch/temp5/replay_group_entering --checkpoints @groupStarts --sites 2 --groups 8 --profiles 0 1 --two-pockets --free-sizes --entering-floor .93 --seconds 9 --finalists 3 --workers 4
python -B -m autoresearch.temp5.group_restore autoresearch/temp5/replay_group_restore --checkpoints @groupRuns --seeds 3 --iterations 125 --finalists 2 --workers 4
python -B -m autoresearch.temp5.group_restore autoresearch/temp5/replay_group_restore_early --checkpoints @groupRuns --seeds 3 --iterations 170 --release .14 --margins .02 .065 --finalists 2 --workers 4
python -B -m autoresearch.temp5.group_restore autoresearch/temp5/replay_group_restore_rotated --checkpoints @groupRuns --seeds 2 --iterations 170 --release .14 --margins .025 .075 --modes fixed allocate --kicks 2 --finalists 2 --workers 4
```

The wall search temporarily replaces flat walls with piecewise-linear profiles. It can prescribe the offsets or optimize them while balancing the signed offsets across individual walls or the entire perimeter. The removal search works from saved shapes before wall closure. [Methods and measured work](../temp5_records.md#temporary-pockets-along-the-walls)

```powershell
g++ -std=c++17 -O3 -Wall -Wextra -shared -static autoresearch/temp5/pocket_pressure.cpp -o autoresearch/temp5/pocket_pressure.dll
g++ -std=c++17 -O3 -Wall -Wextra -shared -static autoresearch/temp5/pocket_pressure.cpp -o autoresearch/temp5/pocket_pressure_adaptive.dll
$wallSeeds = @('autoresearch/temp5/graft_polished_repairs/closest_456_refit_3.csv','autoresearch/temp5/junction_switches_hopper/closest_738_321010.csv','autoresearch/temp5/rigid_pressure_seams/closest_794_72_near.csv')
$wallCheckpoints = @('autoresearch/temp5/group_growth_two_pockets/partial_witnesses.npz','autoresearch/temp5/long_rows_checkpoint_fixed/partial_witnesses.npz','autoresearch/temp5/long_rows_n738_clearance/partial_witnesses.npz')
python -B -m autoresearch.temp5.pocket_search autoresearch/temp5/replay_wall_full --seeds @wallSeeds --amplitudes .13 .31 --recipes 2 --iterations 125 --finalists 2 --workers 4
python -B -m autoresearch.temp5.pocket_search autoresearch/temp5/replay_wall_partial --only-partial --checkpoints @wallCheckpoints --partial-seeds 2 --amplitudes .16 .36 --recipes 2 --iterations 125 --finalists 2 --workers 4
python -B -m autoresearch.temp5.pocket_search autoresearch/temp5/replay_wall_adaptive_full --near --seeds @wallSeeds --modes control adaptive_local adaptive_global --amplitudes .16 .38 --recipes 2 --iterations 150 --finalists 2 --workers 4
python -B -m autoresearch.temp5.pocket_search autoresearch/temp5/replay_wall_adaptive_partial --only-partial --checkpoints @wallCheckpoints --partial-seeds 2 --modes control adaptive_local adaptive_global --amplitudes .20 .46 --recipes 2 --iterations 150 --finalists 2 --workers 4
$openWalls = 'autoresearch/temp5/replay_wall_open'
python -B -m autoresearch.temp5.pocket_search $openWalls --near --save-opens --seeds @wallSeeds --modes control moving adaptive_global --amplitudes .52 .78 --recipes 2 --iterations 170 --finalists 2 --workers 4
python -B -m autoresearch.temp5.pocket_cut autoresearch/temp5/replay_wall_cut --paths $openWalls --starts 3 --removals 3 --iterations 160 --finalists 2 --workers 4
python -B -m autoresearch.temp5.pocket_cut autoresearch/temp5/replay_wall_cut_pairs --paths $openWalls --drop 2 --refill --starts 2 --removals 3 --iterations 180 --finalists 2 --workers 4
python -B -m autoresearch.temp5.pocket_cut autoresearch/temp5/replay_wall_cut_dual --paths $openWalls --drop 2 --dual --refill --starts 2 --removals 3 --iterations 180 --finalists 2 --workers 4
```

The rotated weld runs two copies of the n = 491 donor through the shared matching and geometry code. The recipe output ends with the independent rotation angles in degrees. [Results and counts](../temp5_records.md#rotating-the-two-n--491-donors-for-n--794)

```powershell
$weldReplay = 'autoresearch/temp5/replay_rotated_weld'
New-Item -ItemType Directory -Force $weldReplay | Out-Null
g++ -std=c++20 -O3 -Wall -Wextra -static -I autoresearch/common/cpp autoresearch/temp5/diagonal_weld.cpp -o "$weldReplay/diagonal_weld.exe"
& "$weldReplay/diagonal_weld.exe" --check
foreach ($overlap in @('0', '0.003', '0.012', '0.024', '0.048', '0.075')) {
    & "$weldReplay/diagonal_weld.exe" --rotate autoresearch/temp5/public_refresh/hopper_latest.csv 794 28.666983266916 $overlap "$weldReplay/rows_${overlap}_794.txt" 491 0 0 6.000000108 6.000000108
}
& "$weldReplay/diagonal_weld.exe" --rotate autoresearch/temp5/public_refresh/hopper_latest.csv 794 28.674983266916 0.024 "$weldReplay/rows_wider_794.txt" 491 0 0 6.000000108 6.000000108
```

The movable-seat search adds continuous translation to the regional placement model. It keeps all tiles at unit size and scores full-count proposals only after removing overlap. [Results and counts](../temp5_records.md#choosing-and-moving-seats-together)

```powershell
$env:PYTHONPATH = $env:PYTHONPATH + ';' + (Resolve-Path 'autoresearch/temp5/hop_deps').Path
python -B -m autoresearch.temp5.moving_seats --check
python -B -m autoresearch.temp5.moving_seats autoresearch/temp5/replay_moving_seats --centers 5 --seconds 12 --workers 4 --finalists 2 --without-cuts
python -B -m autoresearch.temp5.moving_seats autoresearch/temp5/replay_moving_seats_wide --centers 4 --radii 4.25 --moves .235 --options 44 --cap .13 --seconds 22 --workers 4 --finalists 2 --without-cuts
python -B -m autoresearch.temp5.moving_seats autoresearch/temp5/replay_moving_seats_cliques --centers 4 --radii 4.25 --moves .235 --options 44 --cap .13 --seconds 22 --workers 4 --finalists 2
python -B -m autoresearch.temp5.refit autoresearch/temp5/replay_moving_seats_refits --bank autoresearch/temp5/moving_seats_warm_bank --sizes 456 738 794 --full 3 --partial 1 --deep 3 --workers 3
```

The expansion search joins four translated regions of a smaller donor and fills both seams with independently phased rails. [Results and counts](../temp5_records.md#expanding-smaller-cores-across-two-seams)

```powershell
python -B -m autoresearch.temp5.growing_seams --check
python -B -m autoresearch.temp5.growing_seams autoresearch/temp5/replay_growing_seams --widths .36 .67 --slack 0 .025 .057 --seconds 1.4 --workers 4 --finalists 1 --unanchored
python -B -m autoresearch.temp5.growing_seams autoresearch/temp5/replay_growing_anchored --interior --tilted --widths .53 --slack 0 .022 .038 --seconds 1.65 --workers 4 --finalists 2
python -B -m autoresearch.temp5.growing_seams autoresearch/temp5/replay_growing_flex --sizes 738 794 --wider .006 --flex .07 --widths .56 --slack 0 .025 .04 --seconds 2 --workers 4 --finalists 2
$expansionSeeds = @(
    'autoresearch/temp5/growing_seams_anchored/verified_456_44.csv',
    'autoresearch/temp5/growing_seams_anchored/verified_456_41.csv',
    'autoresearch/temp5/growing_seams_pilot/verified_738_131.csv',
    'autoresearch/temp5/growing_seams_anchored/verified_738_158.csv',
    'autoresearch/temp5/growing_seams_pilot/verified_794_280.csv',
    'autoresearch/temp5/growing_seams_anchored/verified_794_355.csv'
)
python -B -m autoresearch.temp5.angle_envelope autoresearch/temp5/replay_growing_angles --sizes 456 738 794 --only-seeds --seeds @expansionSeeds --iterations 14 --finalists 2 --workers 4
```
