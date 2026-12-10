# Squares in Squares Explorer files

Support files of the notebook [Squares in Squares Explorer](https://www.kaggle.com/code/nevska/squares-in-squares-explorer),
for the [Squares in Squares](https://www.kaggle.com/competitions/squares-in-squares) competition. The notebook takes this dataset
as an input, together with the outputs of the public notebooks listed in sources.json and of the per-puzzle leaderboard notebook
(inversion/squares-in-squares-per-puzzle-leaderboard).

## Support files in this dataset

- build_viewer.py, codec.py, codec.js, viewer_template.html, i18n.json: the interactive page generator.
- sis_tools.py: reads, checks and scores submissions following the code of the public competition metric
  (metric/squares-in-squares).
- explorer.py: the notebook steps, including the zero-coordinate frontier tables written to the notebook Output.
- sources.json: the public notebooks the default view reads, in priority order.
- credit_table.json: per puzzle, the side of the shortest public packing in this dataset author's record of public outputs, and
  the notebooks or datasets credited for it.
- prev_frontier.json: previous public frontier sides and snapshot date (no coordinates), used for recent gain deltas.
- public_frontier_packings.csv: complete 500,500-row CSV (id,n,square_id,x,y,angle) of the metric-verified shortest Apache 2.0 public and pre-competition SOTA packings per puzzle (credited in sources.json and credit_table.json; ignored by explorer.find_inputs(), never read as a submission of the visitor).
- verdicts.jsonl, viewer_cache.json: metric verdicts and morph-overlap caches computed beforehand (no coordinates).
- cover.jpg: the cover picture (an abstract figure, not a packing of the competition).
- LICENSE, NOTICE: the Apache License, Version 2.0, and attribution notice.

## Output files produced by the notebook using this dataset

When the notebook runs, `explorer.write_outputs()` writes five summary files to `/kaggle/working` (containing sides, scores,
credits and aggregate statistics across all 1000 puzzles, with zero coordinates):

- `per_puzzle_leaderboard.csv`: all 1000 puzzles across the four regimes (`participant_record`, `pre_comp_sota`, `integer_grid`,
  `perfect_square`), combining the per-puzzle leaderboard records (full side, score, team and submission timestamp) with the
  unbroken pre-competition packings and grid baselines.
- `public_frontier.csv`: all 1000 puzzles (38 columns: shell `(k, m)`, all 969 non-integer-`sqrt(n)` scores whether below grid or
  at integer grid, public side and score, per-puzzle leaderboard record and gap, snapshot gain, recognized exact form, and
  tilted/contact/free-square/percolation/morph counts of the shown public packing).
- `shells_summary.csv`: per-shell score and count breakdown for `k = 1..31`.
- `sources_summary.csv`: credited and attached public sources with puzzle counts.
- `frontier_summary.json`: structured totals across all regimes (perfect squares, public below grid, non-square at integer grid,
  composite best known with leaderboard, and snapshot delta).
- `my_submission_comparison.csv`: written only when a copy attaches the visitor's own submission CSV (no coordinates).

It also writes `submission.csv` (500,500 rows, ready to submit): the public frontier composed and checked during the run, from
the public packings only, never from a file of the visitor; its total and SHA-256 are printed under Run details.

Public packings in public_frontier_packings.csv come from the Apache 2.0 public Kaggle notebooks listed in sources.json and credited in credit_table.json; the five summary files written by the notebook to /kaggle/working contain zero coordinates.

Copyright 2026 Nevska. Licensed under the Apache License, Version 2.0 (LICENSE and NOTICE). If you reuse this viewer, code, or its exported tables in a notebook or write-up, please credit Nevska with a link to [Squares in Squares Explorer](https://www.kaggle.com/code/nevska/squares-in-squares-explorer).
