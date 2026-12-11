# Active target: n190 (first strict below 14, then 13.992)

No candidate yet. At the portfolio width, S13 has 182 legal squares as a
near-count reference (side 13.97091644; eight short). The n183 reference
(side 13.99958018) clears 14 but not 13.992; S13 omits n184–196.
Conditional frame transfer across 28 sizes would change the total from
22.07713208 to 22.06306090 at 13.992 if all descendants pass; it is not a
claim that n190 alone meets the 22.04 campaign goal.

Initial angle-only strike screen at 13.992 needs at least 8.104 units of
candidate-favorable chord credit across 13 vertical lines (and
symmetrically, horizontal). Existing n181/n182/n183 bearings allow upper
credits 8.115286 / 9.119466 / 8.893298, so the necessary screen does not
exclude those bearings with all-upright hypothetical entrants. The existing
n174, n177, n178 and n179 bearings fail even with every extra entrant
assigned maximum credit at 45°. This does not certify geometric room,
overlap clearance, or continuation of a donor-seam method.

Reproduce from the G9 project root:
```sh
python -m autoresearch.temp8.dotty_1.n190_campaign.bearing_preflight submissions/submission_13.csv
```

## Backup margin and bearing inventory

Independent replay of the exact shortlist model, dropping n318 and then one
other family, gives these **conditional** totals:

| Further omitted | Exact-model score | Worst single destination grid fallback |
|---|---:|---:|
| None | 22.03411723 | 22.03678985 |
| n190 | 22.04693162 | 22.04960424 |
| n115 | 22.04125517 | 22.04392778 |
| n58 | 22.04676288 | 22.04887107 |
| n92 | 22.04058209 | 22.04325470 |

No surviving trio clears 22.04 even without fallback at the listed widths.
In particular n58's framed offer and n92's crop at n90 are identical and
count only once. If n190 improves beyond its listed width, to compensate for
the omission of n115 / n58 / n92 alone the model needs side respectively
below approximately 13.98990 / 13.98730 / 13.99025 with single-destination
grid fallback. Other remaining widths are held fixed in each scenario.
These are sensitivity estimates, not attained layouts. Recompute the
deduplicated model at the first accepted actual width.

At 13.992, exactly 48 non-axis tiles imply at least 44 above 30° and
38 above 35°, with bearings folded into [0°,45°]; with exactly 50 need at
least 26 above 30°. This is a conservative necessary test before fitting,
not a reason to count either inventory as a valid layout. Verify the full
bearing histogram and actual geometry.

```sh
python -m autoresearch.temp8.dotty_1.n190_campaign.portfolio_guard <baseline-scoring-output>/submission_details.csv
```
