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

## Guarded upright refill around owned tilted material

A full upright rebuild with near-stationary archived non-axis material does
**not** suffice. Retain the tilted cores (absolute folded bearing >0.1°) of
the owned n176/180/181/182/183 layouts, centered at each declared target box.
Every retained tile can independently translate by as much as ±0.03 in each
coordinate and rotate by ±0.022 rad. Allow all remaining squares to be upright
with arbitrary free positions. The respective upper counts through the
widest halo are **187, 181, 183, 186, 188** at *both* tested widths (13.99995
and 13.992). This does not exclude other donors, larger core reconfiguration,
discarded core tiles, or newly introduced non-upright exterior tiles.
At least two of the fills would need to be non-upright for the strongest
188-count core at that halo, even ignoring their own obstacle costs.

An independently moved unit contains the old concentric square of side
`(1−2√2d)/(1+e)−5e−8`, since each new local component of the displacement
is at most √2d and each old projection rises by a factor at most 1+e.
Subtract these inner obstacles from each tested strike. Gaps <1 guarantee
every upright unit contains at least one vertical/horizontal crossing
strictly inside; marker capacity is one per crossing, and the per-line
capacity is the floor of remaining chord length. Maximum-flow/min-cut
bounds this relaxed assignment, not physical placement. Tested 225
strike-grid phase pairs per donor/width/halo; a single winning cut proves
each upper bound. Independent directed interval evaluation recomputed
all 40 winning cuts from local projection inequalities without a solver
and got the same caps.

```sh
python -m autoresearch.temp8.dotty_1.n190_campaign.guarded_refill submissions/submission_13.csv > guarded_refill.json
python -m autoresearch.temp8.dotty_1.n190_campaign.audit_refill submissions/submission_13.csv guarded_refill.json
```

The large archived primary receipt is gzip compressed in the branch.

### Continuous strict-width extension

The count caps also hold over the whole strict range L<14 for the centered
cores, not just at a discrete near-grid width. For L≤13.99995, center the
smaller box in the 13.99995 box; the allowed core displacements stay
unchanged. For L in [13.99995,14), keep each grid's allocation of gap deficit
and let the deficit be 14−L. Every line moves by at most 5×10⁻⁵, and the
center reference moves by at most 2.5×10⁻⁵ in each component. Erode the
inner obstacle further by 2√2 times the sum of those two coordinate
bounds (with guard) and use 14 as the larger residual line-length
capacity. The same compact cuts still yield 187/181/183/186/188 under the
widest halo. Strict gaps below one hold at every L<14. The archived span
cuts pass the same independent interval audit.

```sh
python -m autoresearch.temp8.dotty_1.n190_campaign.guarded_refill submissions/submission_13.csv --top-band > refill_top_band.json
python -m autoresearch.temp8.dotty_1.n190_campaign.audit_refill submissions/submission_13.csv refill_top_band.json
```
