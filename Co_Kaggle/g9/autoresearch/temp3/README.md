# Temp 3 packing experiments

## Result

Submission 9 remains the best v20-verified portfolio at **22.078702196586846**. The first experiment reduced fixed-contact LP solve time. The second generated and polished alternate layouts using shifted rows around tilted bands. Neither changed the portfolio score. The best new full-count seed for n=730 is v20-valid at **27.513078559609**, compared with the incumbent side of **27.511839134057**. The seed CSV also contains independently verified alternates for n=456 and n=499. [Refined seeds](refined_starts/shorter_seeds.csv) · [v20 results](v20_refined.csv) · [Baseline receipt](../temp2/best/result.json)

## Linear programming

The OpenAI paper motivated two experiments. `warm_lp.py` holds the separating faces, angles and coefficient matrix fixed while changing the wall bounds. A persistent HiGHS simplex model reuses its basis across those solves. `axis_lp.py` implements a specialized strongly polynomial solve for the packing case where tilted tiles stay fixed and upright squares move along one axis. Each upright-to-upright constraint gives a directed separation from the earlier square to the later square in the original coordinate order. Contacts with fixed tilted squares give individual bounds. A longest-path pass finds the least feasible coordinate at every node and checks the upper bounds. The pass is linear in graph size after the coordinates are sorted. [OpenAI preprint](https://github.com/openai/math/blob/main/preprints/Strongly-polynomial-linear-programming-November-24-2026/paper.pdf) · [HiGHS basis reuse](https://ergo-code.github.io/HiGHS/stable/guide/further/#hot-start)

The benchmark ran seven layouts, 13 wall settings and two repetitions per solver, using one HiGHS 1.16.1 CPU thread. Timings include model loading or wall updates plus optimization. Pose validation and geometric postprocessing are outside these timings. All 546 LPs reached an optimum, and 364 paired objective comparisons agreed within 3e-8. [Timing table](lp_benchmark/trials.csv) · [Summary](lp_benchmark/result.json)

| Solver | Solves | Total time | Median after the first wall setting |
| --- | ---: | ---: | ---: |
| Cold dual simplex | 182 | 25.34 s | 63.51 ms |
| Cold interior point | 182 | 54.88 s | 197.73 ms |
| Warm dual simplex | 182 | 7.81 s | 12.79 ms |

Warm simplex was **3.25× faster than cold simplex overall**, including the initial solves. This benchmark uses fixed angles and a fixed contact matrix. During the integrated run, two warm solutions exceeded the original-matrix residual tolerance of 2e-8. Cold re-solves recovered both cases, and all 104 wall settings returned acceptable LP solutions. Separately, the longest-path solver matched HiGHS on four controls and six comparisons using competition layouts. The n=730 comparisons used a refined seed with no exactly upright squares, while the n=456 and n=499 comparisons exercised moving rows. A follow-up also allowed snapping angles within 0.0001 radians and checked clearance again. [Integrated LP results](integrated_polish/result.json) · [Longest-path cross-check](axis_lp_crosscheck.csv) · [Angle-snap trials](snap_axis/trials.csv)

## Staggered rows around a tilted band

The triangular-lattice papers motivated alternating row offsets as a local seed heuristic. `row_exchange.cpp` keeps the tilted squares, filters candidate upright tiles against the band and uses bipartite maximum matching to find the largest compatible union of the old upright positions and one proposed row layout. The control sweeps use uniform grid phases. The expanded sweeps add staggered offsets and independently fill rows from their available contact intervals. Horizontal and vertical sweeps use the same geometric checks. In six additional n=730 starts, the warm LP reshaped the tilted subset before row exchange. [Triangular-lattice preprint](https://github.com/openai/math/blob/main/preprints/Universal-optimality-of-the-triangular-lattice-September-23-2026/paper.pdf)

Across 69 seed-and-box trials, the matching sweeps evaluated 4,880,022 row plans. The expanded sweep increased the capacity in 36 trials, by up to 15 squares on a weaker start. The strongest existing partial layouts held the same counts. Eight full-count layouts in the wider test boxes passed v20. Hot LP polishing shortened three of those alternate seeds, and the polished seeds also passed v20. [n=730 trials](n730_trials.csv) · [Warm LP seed trials](hot_n730_trials.csv) · [Other band trials](diagonal_trials.csv) · [v20 checks](v20_layouts.csv)

| Target n | Largest count found just below its verified side |
| ---: | ---: |
| 414 | 413 |
| 456 | 455 |
| 499 | 498 |
| 730 | 729 |

For further work, keep basis reuse for sweeps with fixed matrices. At n=730, test changes to a tilted-band endpoint or joint before sweeping upright rows again. The best one-short geometry survived both the plain and staggered sweeps, while translating or compressing the whole band discarded useful contacts.

## Reproduce from the repository root

Install the shared Python dependencies in the active environment. The HiGHS wheel pin below is for CPython 3.12 on Windows x64. The native search builds with C++20 and the shared geometry and matching headers. Use fresh output paths for repeat runs. [Shared tools](../common/README.txt)

```powershell
$work = 'autoresearch/temp3'
python -m pip install --only-binary=:all: --no-deps --require-hashes --target "$work/.deps" -r autoresearch/common/highspy-windows.txt
$env:PYTHONPATH = (Resolve-Path "$work/.deps").Path
$env:OPENBLAS_NUM_THREADS = '1'
g++ -std=c++20 -O3 -Wall -Wextra -I autoresearch/common/cpp autoresearch/common/cpp/row_exchange.cpp -o "$work/exchange.exe"
& (Resolve-Path "$work/exchange.exe") --check
python -m autoresearch.temp3.axis_lp --check
python -m autoresearch.temp3.warm_lp "$work/replay_lp"
python -m autoresearch.temp3.prepare_seeds "$work/replay_seeds.txt" --tilt-sweep
& (Resolve-Path "$work/exchange.exe") "$work/replay_seeds.txt" "$work/replay_rows.csv" "$work/replay_full.csv" "$work/replay_families" quick
$seeds = Get-ChildItem "$work/replay_families" -Filter '*.csv' | Select-Object -ExpandProperty FullName
python -m autoresearch.temp3.warm_lp "$work/replay_polish" --polish @seeds --reps 1
```

Pass the resulting `offers.csv` to the shared v20 delta tool with `submissions/submission_9.csv` and the receipt and side table in the shared dated records. [Delta verifier](../common/certify_deltas.py) · [Submission 9 receipt](../common/records/2026-12-09/submission_9.json) · [Verified sides](../common/records/2026-12-09/submission_9_verified_sides.csv)
