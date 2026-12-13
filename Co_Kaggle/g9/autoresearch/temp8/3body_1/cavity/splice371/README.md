# n=371: compress by deleting material at staggered interior seams

**The target was 371 tiles in side 19.7758033825991, a 0.0005 reduction from S13. The best was 369. No offer.** The n371 target was chosen for the archived numeric gap of about 0.00927 (~0.000481 aggregate score if matched), not from any external coordinate source.

| Cut construction | Maximum full tiles | Verified side of 369-tile witness |
|---|---:|---:|
| One donor; both halves use the same second cut | 369 | 19.707107342399800 |
| One donor; each half gets its own second cut | 369 | 19.707107342399800 |
| Mix compatible blocks, possibly from different donors | 369 (331 + 38) | 19.739456074187301 |

**How the mechanism differs from cropping.** From a packing of width W and height H, remove an interior *vertical* strip of width max(W−T,0). Keep the whole tiles on its two sides; translate the right block to close the removed width. In each remaining column independently remove a *horizontal* strip of width max(H−T,0), translating its upper block downward. Different strip heights let all four constituent regions move while preserving a separating vertical seam. The shared-cut control forces those two heights to match. We try either initial axis. The mixed-source comparator takes two generated blocks with guaranteed widths summing to at most T; it may reflect/reposition them to join along a straight seam, or use a plain-grid section. The finite mixed library stores the narrowest guaranteed region per available count; it does not exhaust all imaginable blocks or mosaics.

**Why scanning discrete cut events suffices for the stated ideal model.** Along one axis, a tile's retention can change only when the leading cut edge reaches the tile's outer bound or when the other cut edge reaches its opposite bound. Retention uses closed inequalities, so an endpoint includes all tiles present immediately to either side in their respective intervals. The finite union of these thresholds and the two boundary cuts therefore covers the maximum retained count for that cut family. For fixed first cut, the two second-cut optima can be computed independently; bit masks count eligible tiles across all second-cut positions. This argument is exact with exact coordinates. Here trigonometry and event positions use float64 with 2×10⁻⁸ boundary slack; negative results are for the tested numeric family, **not** certified upper bounds for arbitrary packing or deformation. Accepted CSV bytes, not the event model, establish legal lower-bound witnesses.

**Evidence that the extra freedom works.** A synthetic 6×6 integer-cell example leaves one empty column, with different missing rows on its two sides. After a common cross cut at most 23 tiles fit at side 5. Separate second cuts at heights 1 and 4 retain **all 25 at side exactly 5**, accepted on all three pinned v20 routes. Among 84 real donor sizes (complete S13 groups in 372–520), 168 oriented cases and 82,426 candidate first-cut events, staggering improved 102 oriented cases, including 352→358 from transposed n411. An independent Python boolean-mask implementation reproduced the fixture and the three largest real uplifts. But the maximum across the sample didn't change. The two same-donor global winners are byte-identical; their second block is empty. The mixed winner genuinely joined blocks from n409 and n402, but still missed the required count.

**No incidental win at lower counts.** S13 already packs 369 at **19.707106781186588** on every pinned route: the best witness is worse by **0.000000561213212**, consistent with its serialization clearance, and the mixed 369 is worse by 0.0323492930. To check for usable lower-count subsets without making new packings, scan the stored poses for a square window at each lower incumbent. The two byte-distinct witnesses × 350 nontrivial counts returned no hits on either the strict (−10⁻¹⁰) or relaxed (+3×10⁻¹⁰) scan. Perfect-square incumbents cannot beat their area bound; the separate n55 reference was never opened (its already-known looser diagnostic threshold was sufficient). No implicit claim to exclude floating-point-only or rotated/reoptimized gains.

**Replay.** From the G9 scratch/export root containing S13, `local_replay`, `seam` and `slabs`:

```sh
sh research_astra_solver/splice371/run.sh s13.csv research_astra_solver/splice371/replay local_replay
```

`go.py` / `cut.cpp` construct and check the cuts, `case_counts.json` retains all per-donor counts, `result.json` records finalists and receipts, `check.py` independently checks the largest within-donor differences and verifies three CSVs, and `compare.py` / `comparisons.json` compare the saved witnesses and their fixed-pose subsets to S13. No remote writes or layout submissions.

Independent replay matched all numerical window maxima and all three witness files.
