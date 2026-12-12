# Public numeric frontier versus S13

Compare S13 with three published numeric tables, not with imported
coordinates: [Squares Project frontier](https://squaremath.org/frontier.html),
[Couzo's upper-bound table](https://github.com/franciscouzo/square-packing/blob/master/upper_bounds.json),
and [Polkovskyi's upper-bound table](https://github.com/Mishapolk/square-packing-records/blob/main/upper_bounds.json).
The receipt pins the input hashes. These are counts and side lengths;
the script does not read other packings' positions or submit anything.

There are zero shorter sides among the displayed verified bounds
(324, 1,000 and 1,000 comparable counts), at a 1e-8 side tolerance.
Couzo's separate reported field contains seven smaller side leads,
but none appears in its verified field. All seven combined are
only 0.00022614 in hypothetical score savings, about 0.61% of the
0.03713208 gap. Integer frames, deletion and square subdivision
produce no additional projected savings from these seven leads.
The mathematical control checks the aggregate S13 score and a known
five-tile frame-count relation; it does not certify external leads.

So refreshing these numeric catalogues is not a route to the goal.
This does not cover unpublished or other Kaggle geometry. Do not treat
the reported-side screen as an offered packing or an achieved score.

Run from the existing calibration environment:

    python strategy/public_numeric.py s13.csv frontier.html couzo.json polkovskyi.json public_numeric_receipt.json
