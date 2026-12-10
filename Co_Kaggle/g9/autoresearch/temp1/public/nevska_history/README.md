# Squares in Squares: Per-Puzzle Records History

Structured historical dataset for the notebook [Squares in Squares: Per-Puzzle Records Evolution](https://www.kaggle.com/code/nevska/squares-in-squares-per-puzzle-records-evolution),
tracking the complete public evolution of per-puzzle records in the
[Squares in Squares](https://www.kaggle.com/competitions/squares-in-squares) Kaggle competition.

## Provenance (100% Public, Zero Coordinates)

Every record in this dataset is extracted directly from versions **`v1..v70`**
(`62` unique snapshots, up to `2026-12-05 10:14:17 UTC`) of the official host notebook
[Squares in Squares - Per-Puzzle Leaderboard](https://www.kaggle.com/code/inversion/squares-in-squares-per-puzzle-leaderboard) by `inversion`, combined with the public
Top-100 overall competition leaderboard snapshot (`2026-12-05`) and the elementary grid baseline `ceil(sqrt(n))`.

- **Zero packing coordinates** (`x`, `y`, `angle`, `square_id` are completely absent).
- **Zero private competition data or team-internal insights**.

## Competition Eras Documented

1. **`pre_launch` (`v1-v6`)**: pre-launch host baseline.
2. **`launch_pre_patch` (`v7-v15`, Oct 20 - Oct 27)**: early competition submissions prior to the October 27 metric patch.
3. **`clean_12dec` (`v16-v29`, Oct 27 - Nov 14)**: clean patched metric era with 12-decimal displayed sides (`489 -> 497` active puzzles).
4. **`clean_50dec` (`v30-v70`, Nov 14 - Dec 5)**: 50-decimal `L_full` precision era (`497 -> 498` active puzzles, composite score `22.028024`).

## Files Included

- **`snapshots_index.csv`**: One row per version (v1 to v70) of inversion's Per-Puzzle Leaderboard: timestamps, eras, composite 1,000-puzzle score, active record count, team diversity, and market concentration (Top-1, Top-3, HHI).
- **`record_snapshots_long.csv`**: Long-format panel of every participant per-puzzle record across all unique active snapshots (v7 to v70): side length (display and 50-decimal L_full), score, baseline gain, team name, and UTC timestamp.
- **`record_events.csv`**: Chronological log of all observed record-setting transitions across v1 to v70: previous holder, side and score improvement (delta_L, delta_score), improvement tier (geometric leap vs precision polish), and reign duration.
- **`puzzle_evolution_summary.csv`**: Complete 1,000-puzzle summary (n = 1..1000): shell coordinates (k, m), regime (participant_record, unbroken_pre_comp_sota, unbroken_integer_grid, perfect_square), post-patch turnovers, total drops, and post-patch crack flags.
- **`team_evolution_snapshots.csv`**: Team-by-version panel tracking per-puzzle records held, rank, share, gains, losses, and frontier score carved at each unique snapshot.
- **`team_hall_of_fame.csv`**: All-time and post-patch summary of all 182 teams that ever held a per-puzzle record: current records, peak records, total events, score carved, reign statistics, mean held puzzle size, and overall public LB rank.
- **`public_leaderboard_snapshot.csv`**: Top-100 public overall competition leaderboard snapshot (2026-12-05) joined with current and historical per-puzzle record counts.
- **`evolution_metadata.json`**: Structured metadata describing version range, era cutoffs, headline counts, and zero-coordinate provenance.
- **`cover.jpg`**: Abstract cover figure illustrating the per-puzzle records timeline.
- **`README.md`**: Dataset documentation, methodology, era definitions, and provenance.
- **`LICENSE`**: Apache License 2.0 full text.
- **`NOTICE`**: Apache License 2.0 attribution notice.

## License & Attribution

Copyright 2026 Nevska. Licensed under the Apache License, Version 2.0 (`LICENSE` and `NOTICE`).
Underlying per-puzzle leaderboard data courtesy of `inversion` ([Squares in Squares - Per-Puzzle Leaderboard](https://www.kaggle.com/code/inversion/squares-in-squares-per-puzzle-leaderboard)).
