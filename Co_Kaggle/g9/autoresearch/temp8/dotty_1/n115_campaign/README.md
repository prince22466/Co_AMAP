# Active target: n115, strict below 11 then ≤10.992

This is the third target on the agreed shortlist. No candidate yet. Pinned
S13 has n109 at 10.94928958 and n110 at 10.99678340; n111–121 use the
intentional grid fallback. At the portfolio width n109 is six short. The
necessary angle-only screen calls for at least 30 non-axis tiles there.
The conditional frame projection from exactly 10.992 covers 16 destination
counts and places the total at 22.06752195 if all transferred layouts pass.
This seed alone does not achieve the campaign goal.

Prior joint and fanned row phases, arbitrary train lengths, and two- or
five-row releases from 3body_1's 101-tile seed were exhausted (PR #290
commits 7d1376c, 652c15b, and f746396). Avoid those states and do not rescale
the retired n190 winding/Y or n318 rigid interleaving. The next comparison
must be physically credible at n115 and use exact local verification; a
low-count diagnostic is not progress toward the score.

At 10.992 the required aggregate chord credit is 5.08 in either direction.
With exactly 30 tilted tiles, even all at 45° leave only 0.0235522 credit
slack, so at least 29 must be above 30° and at least 27 above 35°. At
10.99995 these thresholds for 30 tilted tiles are 22 and 11. Bearings are
folded to [0°,45°]; the bounds assume arbitrary independent position phases
and do not certify contacts or capacity. Both n109/n110 bearing histograms
pass this necessary test even adding six/five *hypothetical* upright tiles;
allowing the bearing inventory is not evidence that the extra room exists.

```sh
python -m autoresearch.temp8.dotty_1.n115_campaign.inventory submissions/submission_13.csv
```
