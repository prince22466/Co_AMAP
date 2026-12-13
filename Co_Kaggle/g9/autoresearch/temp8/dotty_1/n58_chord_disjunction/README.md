# n58 first checkpoint: n56 central-chord disjunctions

Work from two actual four-route legal n55-derived 56-square layouts just above side 8: the targeted carry witness 8.000000139673516… and the earlier transport witness 8.000005172218403…. No n57/58 geometry is attempted until a legal n56 strictly below 8. This does not retry single-tile detours, hinges, ribbon growth, 1-D assignment, cyclic aspect, or cold near-grid restarts.

A square rotated at folded angle `a` contributes a chord of length `1/cos(a) >= 1` at each ordinate in its **flat central chord** interval, of half-width `(cos(a)-sin(a))/2`. Any intersection of eight such intervals, either horizontal or vertical, is physically forbidden when the box side is under 8, no matter how the other tiles sit. The near-grid jams therefore cannot be diagnosed only by logging an initial nominal straight rail. Enforce a persistent hard disjunction for each detected set of eight: at least one pair of their central intervals has to separate. Add newly detected core sets as the 2-D centers change and full signed SAT choices for newly colliding pairs. There is no prescribed single-tile trajectory.

Three real-scale bearing profiles (two archived sources and one deterministic pivot on all offending core members), two widths (7.99995 and 7.980), and matched SAT-only controls give 12 campaigns. Centers are jointly variable within ~.88 per coordinate. Fixed-bearing SAT-cut models use 3e-8 nominal guard and a 2.8s solver time limit per phase. Reported infeasibility is for that guarded, restricted solver model; a time-out is not infeasibility. No claim follows for different angles or general n56/n58.

## Observed result

No legal n56 below 8. Newly encountered eight-fold chords continued to appear after separation cuts against the original sets. The strict carry-derived guided incumbent peaked at SAT penetration 0.498517 vs matched 0.747649, both far from legal. Seven of the 12 branches stopped with guarded numerical infeasibility and the rest timed out unresolved. No n57/58 extension, fitter, score offer or upload. Wall-clock-limited MILP outcomes may vary between replays; the analytic obstruction below can be reproduced without that solver.

## Whole-neighborhood analytic motion audit

Enlarge the absolute folded bearing by an allowed independent angular motion `tau`, clipping its upper limit at 45°. This gives a conservative *smaller* central interval for every tile. Intersect all these guaranteed intervals for an offending eight-piece set. If the intersection has positive length `D`, arbitrary independent center displacement **less than D/2 per coordinate** cannot remove the common physical chord. Every placement in that neighborhood is impossible below 8, even while other squares are unconstrained. Direct rotated polygon segment intersections check the claim without going through the chord formula.

| Exact seed | ±.10 rad bearing | ±.176 rad | ±.25 rad |
|---|---:|---:|---:|
| Carry, 8.000000139673516… | .2834310466660 | .2405752531098 | .1965999035785 |
| Transport, 8.000005172218403… | .4453707384345 | .4025149448783 | .3585395953470 |

Entries are excluded open center-component radii, not suggested successful motions. This is stronger than the old narrow local locked-rail diagnosis and explains why bending only one small region is not a credible restart. It does not exclude larger rearrangements.

## Reproduce

From the G9 project root:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -Wignore -m autoresearch.temp8.dotty_1.n58_chord_disjunction.cuts \
  autoresearch/temp8/dotty_1/ultra_56 n56_chord_replay
python -Wignore -m autoresearch.temp8.dotty_1.n58_chord_disjunction.motion_audit \
  autoresearch/temp8/dotty_1/ultra_56 n56_motion_replay
```

Measured 19.824s wall for the bounded search and 1.203s for analytic motion control. Archived `run/receipt.json` SHA-256 `718810d682ccca1c352142a04fa3e76d72977b6b532c7a4b8d62f288cf07abe5`; independent `motion_run/receipt.json` SHA-256 `fcca8673ce855cca7cbc17da49db6d1ad7ee52e4ebd0c12f4a01037a6b26d146`. Both source 56 layouts pass all four pinned parser routes; no new candidate CSV was generated.

Independent parent rerun reproduced the motion receipt byte-for-byte, the exact source fixtures, and the same no-candidate decision. The time-limited fitting trace is preserved separately in `replay/receipt.json`; some bounded MILP traces can differ.
