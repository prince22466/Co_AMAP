# n915: changed supports, but a wider box in all four pairings

**No score gain.** A signed angle gradient across 34 connected squares
lost to a constant rotation at both signs and both equal RMS amplitudes.
All eight changed boxes were legal, but even the best was wider than the
untouched reference. No upload or changes to other counts.

| Offset (radians RMS, signed) | Gradient side | Constant side | Gradient minus constant |
|---|---:|---:|---:|
| +.001 | 30.739406065377 | 30.738465829069 | +.0009402363 |
| −.001 | 30.739408422066 | 30.739057204704 | +.0003512174 |
| +.009 | 30.749662110184 | 30.741635552481 | +.0080265577 |
| −.009 | 30.749677339190 | 30.747436563062 | +.0022407761 |

Each number is the worst side on the saved bytes across the literal,
pandas round-trip and pandas default routes. Before the experiment,
the literal and round-trip source side was **30.73814901119267909756887412846829306528052158085024**.
Raw default rejected the source with “Squares overlap (certified)”.
Resolving that stress-case rejection is not an improvement against the
literal score. The source after the common export guard reached
30.738149040930829, and the zero-turn center refit 30.738149040930688.
Both and all eight changed exports passed all three routes. None beat
the literal side, even before considering the 0.00001 practical gate.

## What was selected

The exact source wall owners at the precision of the 75-digit support
calculation were west 146, east 429 and 898–913, south 291 and 303,
north 145. The x and y spans differ by only 2.61e−15. No member of
the changed strip owns any of those extrema. Moving just the strip and
freezing all other centers could not improve either span. **All 915
centers** could move in every paired comparison.

From near contacts (maximum signed square-axis gap ≤1e−7) take the
connected component of ID 18 with both bearings folded into
[−21.8°,−20.6°] and neighboring difference ≤0.25°. This gives 34 IDs
on 63 linking edges, 71 total internal and 39 boundary contacts.
The ordered IDs, source hashes and independent wall measurements are
in `out/source.json`. This was a targeted test on an owned S13
layout, not blind inference. There is no hitting-set search, signed
plane deletion, angle menu or trust-box impossibility claim here.

**Static motivation, not a load proof.** Assign the most open native
normal to each near contact. Add all near wall contacts. At a tile,
if the incident inward reaction directions all lie in an open semicircle
(angular gap >π+1e−8), no nonzero nonnegative combination can balance
there. Iteratively peel such incident edges. Direct the remaining
edges by the sign of their x or y component, ignoring magnitudes ≤1e−6.
A through link lies on a directed walk from one wall to its opposite.
The diagnostic retained 2,074 of 2,650 rows and identified 43 x-dominant
and 67 y-dominant through links incident to the strip. Omitting these
34 vertices in this diagnostic alone peeled everything. With all
near-tied directions rather than a single choice, 5,047 rows still
remained after omission, but neither axis had a through walk. These
are screening observations, not multipliers, force certificates, or
instructions to remove physical tiles.

For selected tile i let gᵢ=(yᵢ−mean y)/sd y, population sd 2.3247176081.
Compare a prescribed angle increment αgᵢ with α, same L² norm, both
signs. The largest |gᵢ| was 1.77037. At fixed centers the instantaneous
source-plane gap derivatives for the two fields are:

| Pair | Main axis | Constant | Gradient |
|---|---|---:|---:|
| 25–26 | x | +.4902 | +.7192 |
| 73–81 | y | −.1205 | +.1767 |
| 81–82 | x | +.4902 | −.7192 |
| 26–34 | y | −.1205 | −.1767 |

These differentiate each active native-axis formula including its
owner-normal turn, not the reoptimized side. One sign can initially
open one x/y combination while tightening the opposite pair.

## What actually happened

Each arm minimized a common side twice with fixed bearings, using
the least restrictive native axis at the current centers, then
reselecting all axes for pass two. The 3,560 modeled pairs suffice:
√2(1+2·.18)<1.93. All walls stay enforced. The unguarded trust box
is tighter by 3e−8 per coordinate to allow for center dilation.
Final centers alone were enlarged by 1+1e−9. Every parsed endpoint
was rechecked on all 418,155 pairs (circumscribed-circle separation
beyond 1.43, all four square axes otherwise), four walls per tile,
actual angle and center bounds. Across the ten exports, the tightest
independent floating gap and wall margin were 9.4932e−10 and
4.99975e−10. The pinned v20 receipts are the separate metric checks.

The best gradient (+.001) broke **34 x and 43 y** original strip
planes by at least 1e−6 at true unit size. Of these, **32 and 36**
respectively were again near contacts on post-fit directed through
walks with a new separating direction. The second LP also assigned
numerically positive multipliers (>1e−7) to **25 and 23** broken
links, respectively. On the *unguarded* second LP, opposing wall
multiplier sums agreed to numerical precision and split approximately
.74227 x / .25773 y, vs .85097 / .14903 for the zero arm. Some centers
landed on trust boundaries, but none had trust multiplier magnitude
over 1e−7 on these final LPs.

The multipliers describe the chosen LP solution, **not an exact
certificate**. The graph and numerical loads need not agree. For
example the +.009 gradient final max-gap diagnostic has no post-fit
through walk at the stated tolerances; the actual LP planes still
carry numerical load. Ties and reselected directions matter. Neither
the four losses nor these loads exclude other strip choices or a
different n915 packing.

All 18 of 18 LPs returned status 0. Single-thread trial including
source controls and saved-byte checks: 47.033 process CPU s of 90;
largest observed solver-call CPU 0.423 s, with 2 s time limit per
call. Static replay is separate and never runs a fit.

## Replay

From this packet, with the original scratch layout:

    sha256sum -c checksums.txt
    ./run.sh audit out | cmp - audit.json
    RECHECK=1 ./run.sh audit out | cmp - audit.json

The audit verifies the pinned input and its three routes, selection,
18 saved primal and dual systems, all ten exports' hashes and exact
re-serialization, the parsed physical diagnostics, and recorded metric
statuses. **RECHECK=1** also reruns the pinned v20 evaluator on all
ten saved CSVs through the three readers. No optimizer is invoked.
`out/trial.json` includes every step status, time and side; the
18 NPZs store centered pre-guard solutions, chosen axes and numerical
multipliers. The CSVs are group-only diagnostics, not portfolio files.

For a relocated packet use
`RECHECK=1 ./run.sh audit out /path/to/g9-temp8 /path/to/local_replay | cmp - audit.json`.
Default scratch root is ../../..; user-provided root must contain
`s13.csv`, `seam/`, `research_astra_solver/` (including compact/
and orbits/), and the evaluator path defaults to `local_replay/`.
Dependencies are Python, NumPy, SciPy, pandas, mpmath and those owned
helpers. The runner imports the baseline CSV reader and verifier in
`compact/transfer_patch.py`, which imports the notebook-hash-checked
`autoresearch.common.metric_v20`. Only the n915 group is parsed for
poses. The registered planning notes are in PLAN.md. Do not rerun
the trial as a validation step.
