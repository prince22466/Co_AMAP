# Temp 7 results

Starting from Submission 12 at 22.07728269535507, the final portfolio scores **22.077132078057012** under local v20. It improves 46 distinct sizes. [Final CSV](temp7/refined_submission.csv)

The Temp 6 bounding-box and rigid-rotation screen covered all 1,000 sizes across 11 cached portfolios. Among 10,559 groups there were 4,891 distinct coordinate layouts. The 44 winning groups came from the cached Hopper portfolio. Size 974 recovered the most, about 0.00005833 points. Size 297 needed a slight increase in center distances to pass all three parser checks. The archived replacements together scored 22.077132102867118. [Screen](temp7/screen.csv) · [Archive checks](temp7/checks.json) · [Assembled archive receipt](temp7/receipt.json)

The refinement pass screened all 559 submitted layouts for center contraction and tried contact optimization on 36 selected sizes. Sizes 637, 785 and 908 improved, with 908 also appearing among the archive gains. Reopening the final CSV reproduced the selected coordinates and the decimal, float64 round-trip and default pandas verifier results on the refined groups. The score uses verified sides for the other groups and the official grid fallback for omitted sizes. [Refinement trials and final receipt](temp7/refinement.json)

## How we found and made the improvements

**1. Look for an existing layout that already fits a smaller box.** Temp 6 checked ten high-gap sizes. Temp 7 used the same inexpensive test on every size in Submission 12 and ten cached portfolios. For each complete layout, we measured the width and height across all tile corners. The larger dimension is the enclosing square's side. We also tested rotating the whole layout. All 44 winners came from Hopper in their saved orientation. We ranked them by points available, calculated as `(old side - candidate side) / sqrt(n)`. At **n = 974**, replacing Submission 12's coordinates shortened the side from **31.691891615239** to **31.690071244362**, saving **0.000058328445** points from that one replacement. [Ranked offers](temp7/offers.json) · [Hopper coordinates and contributor credits](temp5/hopper_v131/per_n.csv)

**2. Look for space between tiles that we can remove locally.** For each of the 559 submitted layouts, we kept every tile at unit size and tested moving its center toward the mean center by a common scale factor. The closest pair of tiles limited how far we could move them while retaining clearance. We then selected 12 sizes from each of three rankings: largest archive gains, largest remaining gaps to published sides, and largest estimated gains from this contraction. All three local winners were the top three in the contraction ranking. [Selection and trials](temp7/refinement.json)

**3. Tighten those layouts and measure which moves helped.** Starting from the contracted layout, a linear program moved individual tile centers with angles fixed, seeking a smaller box while keeping neighboring tiles separated. We then tried three rounds of small angle changes and one final fixed-angle pass. At **n = 637**, contraction alone predicted about **0.00000002092** points. Moving individual centers brought the verified gain to about **0.00000002451**. The angle trials produced no further shortening for any of the three winners. [Optimization code](temp7/refine.py) · [Measured steps](temp7/refinement.json)

| Locally refined size | Side before local work | Verified decimal side after |
|---:|---:|---:|
| 637 | 25.743470266828896 | 25.743469648334202 |
| 785 | 28.509161614091810 | 28.509161605565245 |
| 908 | 30.605884508484575 | 30.605884508480620 |

**4. Verify before counting the gain.** We kept a replacement only when pinned v20 accepted it through all three CSV parsing paths and even the largest measured side beat the previous verified side. We repeated the checks on changed groups after saving each assembled CSV. The archive replacements saved **0.000150592488** points, or **99.98%** of the total. Local tightening saved a further **0.000000024810**. Size 908 improved in both passes, giving 46 distinct improved sizes overall. [Archive verification](temp7/receipt.json) · [Final verification](temp7/refinement.json)

To reproduce from the repository root, put the Temp 1 dependencies on PYTHONPATH and run the modules `autoresearch.temp7.screen`, `autoresearch.temp7.verify` and `autoresearch.temp7.refine` in order with `python -m`.
