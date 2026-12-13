# n161: counted two-stack tapered seams

**No n158 or n161, no score offer.** This is a finite local whole-tile material test. Only owned S13 donor poses were loaded. No fitter or upload was started.

[McClenagan's asymptotic construction](https://arxiv.org/html/2602.01484v1) motivated shortened, differently inclined stacks around a taper; no paper coordinates or small-count feasibility were taken from it. [De Winter's slit-density result](https://squaremath.org/result/t-380.html) bounds the optimal n161 side below by 12.8646284261. Its wall-distance 4.25 only helps prioritize cut locations; it neither supplies configurations nor guarantees spare room. The tested 12.9626404 is a campaign projection gate, not a packing claim.

## What was counted

Pay out a tapered cluster of nearby axis/oblique squares from an otherwise exact owned n157 or n156 at box side 12.99995, or n155 at 12.9626404. Keep all other labels fixed, preserving tiny validated contact clearance. The new material must be at most two complete straight stacks, each of whole unit squares, individually freely translated inside the guarded patch window. Compare same-long-axis bearings with any two distinct declared long-axis bearings, including transverse and different tile bearings. A stack of k abutting squares has the geometry of a k-by-1 rectangle; physical display stacks carry small gap pads.

For a fixed length and bearing, exact-shape rectangular Minkowski exclusions against retained tiles and generous wall checks give a continuous planar feasible center region, not a sampled phase bank. For two such independent regions, pick one of the signed rectangle SAT axes. The maximum separation on it is the maximum support coordinate in one feasible region minus the minimum in the other; the two extrema may be attained independently. Existence along any SAT axis exactly decides that rectangle pair in the ideal continuous model. The numerical implementation erodes exclusion shapes and enlarges the box for conservative upper counts, does the reverse for actual physical witnesses, and checks the final ordinary unit squares through pinned v20 and all four parser routes. Guarded floating geometry is not formal interval arithmetic.

A 12-unit planted control distinguishes the two mechanisms: the straight parallel condition restores five of the six held-out units at most, and a two-bearing 4+2 restart restores all six, certified at side 4.030449700000001.

## Results

| Test | Donor/width | Number of cuts | Parallel ideal upper | Mixed ideal upper | Best physical replacement count |
|---|---|---:|---:|---:|---:|
| Area-ranked taper | n157 / 12.99995 | 24 | 155 | 155 | 155 |
| Area-ranked taper | n156 / 12.99995 | 24 | 154 | 154 | 154 |
| Area-ranked taper | n155 / 12.9626404 | 24 | 154 | 153 | 154 |
| Original adjoining runs | n157 / 12.99995 | 10 | 155 | 157 | 153 |
| Original adjoining runs | n156 / 12.99995 | 3 | 155 | 156 | 153 |
| Original adjoining runs | n155 / 12.9626404 | 10 | 154 | 155 | 153 |

Every cut was area-qualified for at least one net extra unit. Across the compact n157 cuts local empty area exceeded removed count by at least 1.82. The adjoining-run test starts from genuine donor runs, uses their observed bearings, and adds candidate inclinations from the stack span equation m cos(t)+sin(t)=available width. An ideal upper of 157 is not a reconstructed packing: the separately verified original material is the real n157 control; guarded physical replacement witnesses were lower. Continuity is in the stack translations only. These finite bearings/windows and fixed exteriors do not rule out bending, a third independently moving run, or redistributing exterior material.

## Replay

From the G9 project root with the pinned baseline/scorer:

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    R=/tmp/n161-stacks
    python -m autoresearch.temp8.dotty_1.ultra_161_trapezoid.stack "$R/compact" --patches 24
    python -m autoresearch.temp8.dotty_1.ultra_161_trapezoid.paired "$R/paired" --patches 10
    python -m autoresearch.temp8.dotty_1.ultra_161_trapezoid.audit "$R"

Dependencies: NumPy, SciPy, pandas, GEOS C library, shared SAT/aperture/scoring utilities. The early broad pilot in `run` is superseded; use `compact/report.json`, `paired/report.json` and `audit.json`. No escalation is credible within the tested two-stack model.

Large JSON reports are archived as `*.json.gz`; decompress with `gzip -dk` or regenerate with the replay commands.
