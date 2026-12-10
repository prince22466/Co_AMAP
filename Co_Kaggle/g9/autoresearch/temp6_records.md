# Temp 6 results

The Submission 11 top ten were screened across 110 portfolio groups. Two archived replacements passed decimal, round-trip float64 and default pandas parsing. The assembled portfolio scores 22.07728269535507 under local v20. All ten published targets remain open.

| n | Previous side | Accepted side | Remaining side gap |
|---:|---:|---:|---:|
| 962 | 31.50343015260149 | 31.50322338563510 | 0.013832964434 |
| 332 | 18.73945551205687 | 18.73945551200362 | 0.007748194927 |

Rigid rotation was screened using the convex hull of all tile corners and all support-change and equal-width angles. It yielded no additional accepted gain. A fresh Hopper download contained exactly the cached v131 submission (SHA-256 ba7c3fed141e51384942bcf98422ee8afc15c115989bb585eeacd6b173a44b39).

The Temp 5 rectangular crop search tested Submission 11 and Hopper v131 at 22 orientations, using boxes one millionth shorter than each Submission 11 side. Across 101,792,262 window positions, nine sizes topped out one tile short. At 962 the full crop was wider than the accepted archive entry. The 729-tile crop from the 785-square donor is available for further repair at side 27.5091618258551.

## How to screen for quick improvements

1. **Choose sizes by potential payoff.** Start with the latest verified submission. For each size with a published side, calculate `(current side - published side) / sqrt(n)` and screen the largest positive gaps first. This ranks the points available if the published side can be matched. [Bottleneck ranking](bottlenecks.md)
2. **Look for coordinates already on hand.** For each chosen size, extract the complete layout from each saved portfolio. A portfolio is a file of square positions and angles for multiple sizes. Check that square IDs cover 0 through `n - 1`, keep the original coordinate strings, and record the source filename. Temp6 compared ten archived portfolios with Submission 11.
3. **Measure before verifying.** Compute the bounding box of all tile corners and take the larger of its width and height. Temp6 sent layouts to verification when this side beat the incumbent by more than `1e-12`. It also tested rotating the entire packing as a second inexpensive screen. Cache identical candidates so repeated portfolios incur only one verification. [Screening code](temp6/screen.py)
4. **Verify the gain from the saved coordinates.** Run pinned v20 on the decimal CSV, the float64 round trip, and the default pandas float parser. Keep a replacement only if all three accept it and the largest of the three sides beats the verified incumbent. After merging the winners, reopen the assembled CSV and audit its changed groups. [Audit code](temp6/audit.py)
5. **Rank winners by points actually recovered.** Calculate `(current side - verified replacement side) / sqrt(n)`. In Temp6, the archive search recovered about `6.67e-6` points at 962 and `2.92e-12` at 332. Both qualified, but 962 accounted for practically the entire gain. For a size with no verified winner, record which archives were checked so the next run can focus on new sources or new constructions. [Verification receipt](temp6/receipt.json)

From the repository root with the Temp 1 packages on PYTHONPATH, run `python -m autoresearch.temp6.screen`, then `python -m autoresearch.temp6.audit`. Reproduce the crop experiment with `autoresearch/temp5/rectangle_crops.exe autoresearch/temp6/crop_boxes.csv autoresearch/temp6/crops submissions/submission_11.csv autoresearch/temp5/hopper_v131/submission.csv`.

[Plan](temp6/plan.md) · [Portfolio trials](temp6/screen.json) · [Crop results](temp6/crops/summary.csv) · [Score receipt](temp6/receipt.json) · [Assembled submission](temp6/submission.csv)
