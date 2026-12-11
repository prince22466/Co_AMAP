# n105: a jagged seven-tile graft displaced eight

**No n105 offer.** The n104 receiver is already legal at 10.707106781186557; S13 n105 uses 10.789303783742995. Adding one extra unit at the receiver's side would conditionally save ~0.00802 aggregate points. That is leverage from a known lower-count layout, not a published achievable n105 gain. No meaningful shorter reference side was found in the numeric snapshot for the eligible fresh mid-size counts.

| Retained matched registration | Best count at half gap, 10.74820528 | Best count at S13 minus 0.0001, 10.78920378 |
|---|---:|---:|
| Filled convex-hull control, genuinely changed | 101 | 101 |
| Actual union of foreign squares, genuinely changed | **103** | **103** |
| Allow identical old poses | 104 | 104 |

The separate near-source side screen (source +10⁻⁶) gives the same counts. Guarded CSVs measure **10.707107072399760**, 0.00000029121 wider than the literal source; they are not reported as exact same-box fits. Raw reconstructed near-source finalists without serialization guard were rejected by at least one parser. Identity replay can simply keep the n104 source bytes unchanged.

## Tested family and control

Start at the n104 angled chain and its axis-parallel banks. Use a surviving axis/tilted pair as nonparallel context, compare their relative vector in a symmetry-normalized frame, and require the foreign patch to touch both context neighborhoods. Extract connected three-, five- or seven-tile motifs on the donor's physical near-contact graph. Require mixed bearings and at least 0.12 tile area inside the motif's convex hull but outside its material. Pair registration uses the actual donor poses; it does not interpolate layouts, lay straight cuts, or regrow squares. Both host landmarks must survive. Evict precisely the host tiles intersected by the proposed patch, then independently check the full emitted geometry with the pinned v20 CSV routes.

The matched control fills the *same registered motif's* convex hull before deciding which receiver positions must be vacated. This isolates whether neighboring tiles can occupy recesses the convex hull erases. The finite screen examined 54 complete foreign donor groups, 1,263 donor anchor pairs, 9,280 matching motif occurrences, 2,938 deduplicated shape/context descriptors, and 671 templates after deterministic per-size/per-motif stratification. Twenty donor sizes reached 4,048 registrations. The true polygon union helped preserve context or avoid an extra eviction in 512; it still never gained a tile. The chosen anchors were blocked in 4,008 hull placements versus 3,512 actual-union placements. No conclusion is made about other donor poses, transforms, or new motif families.

## Near miss, not a numerical collision

The best changed n103 uses n170 squares **82,85,86,150,160,161,163**, registered against host IDs **84,96**. Six incoming square poses repeat existing host poses; the seventh changes the geometry. Genuine-unit overlap forces eight evictions rather than the six or fewer needed for 105: host IDs **22,29,83,86,87,94,95,97**. Seven have near-unit maximum SAT penetration; ID 22 is above **0.12132034355963**. Both landmarks survive. `margins.py` independently recomputes all 728 receiver/proposed pair depth intervals from the pre-serialization decimal coordinates using 65-digit interval arithmetic and rounds outwards; `margins.json` stores the donor/receiver labels and per-contact margins.

The strongest actual n103 is **0.02787502504 worse** than S13 for 103. The strongest valid nonidentity hull control at n101 is 0.17157316647 worse than S13 n101. On the exact n103-winning registration its matched hull blocks 14 positions, including both protected anchors. Without the anchor requirement its 97 actual squares are legal but are 0.7071070724 worse than the n97 grid fallback of 10; this is a diagnostic only, not a valid anchored control. A positive hand-constructed oblique-notch fixture grows 5→6 in the same footprint and keeps both landmarks, whereas convexifying the patch would evict one landmark.

## Replay

From the G9 scratch/export root:

```sh
sh research_astra_solver/graft105/run.sh s13.csv research_astra_solver/graft105/replay local_replay
```

`results.json` / `donor_cases.json` contain the per-threshold winners, donor IDs and counts. `nonid_1_2.csv` is the strongest genuine 103; `nonid_0_2.csv` is the best allowed hull 101; `matched_hull_geometry.csv` is the 97-square diagnostic with the lost context. `checks.json` records legal endpoints, raw guard ablation, own-count comparisons and planted fixture; `margins.json` records the independent collision audit of the near miss. No submission or remote changes.
