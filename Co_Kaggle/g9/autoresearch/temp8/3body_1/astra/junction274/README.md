# n273 → n274: can one extra square be absorbed at a grain interface?

**No, in these eight matched starts.** All 16 full-count end layouts are legal on all three pinned v20 routes, but none beats even the n274 grid fallback **17**. The predeclared milestone was **16.990**. No larger count or off-protocol follow-up was run.

| Same S6 donor, same full-size entrant and location | Best verified n274 side (worst of three routes) | Final objective evaluations across 8 starts |
|---|---:|---:|
| Distributed row-end displacement and unrestricted repair | **17.0582120548527421** | 38,033 |
| Local-void birth and identical unrestricted repair | **17.0600243850059475** | 38,037 |

Treatment won five of eight paired comparisons. Its median paired side difference was −0.000826 but its **mean was +0.000008** (slightly worse), because one matched sector lost 0.007494. The four corners are near quarter-turn copies, so these are not eight independent examples. Neither proxy improvements nor beating the local comparator is a competition gain.

## Physical premise and failure

Start: the n273 block of the owner's unmodified S6, exact width 16.9781210237. Its 273 source rows have SHA-256 c66c78787635fbc5f6a8af9f13d276c966649d8b397b708dfa770da0ec4b66d6 including the original header. Read only through its last row; neither target geometry nor an external shape source was used. This is a staged archive input, not a claim about its original inventor. An edge at SAT gap ≤0.01 and center distance <1.6 identifies one connected 121-tile tilted network and four separated 38-tile axial networks. There are 52 near-contact cross edges spanning 44 tilted and 40 axial tiles. The native box has 15.25659 units of free area. Approximate 0.01-spacing pixel measurements put 12.14 of it within 0.5 of **both** materials. Free area is distributed, not unit-square capacity.

For each corner, split its contact arc by the tangential coordinate of its center. The largest measured worst SAT margin for a standalone new full square was −0.1896 to −0.1820 across the eight sectors: no sampled slot was empty. These figures are *not* exhaustive geometric bounds. Each treatment used a dynamic program over the ordered axial and tilted row ends, with tangential shifts, transverse escape and reversal penalties; all first-stage realized row orderings stayed strictly monotone. These shifts were propagated by a harmonic interpolation into both interiors (71–84 donor tiles moved at least .05), unlike direct placement. Both arms then had free x, y and bearing on every tile, four matched SAT/true intersection area stages, a fixed-angle exact affine fit after each stage, and 16 full-unit linearized angle correction attempts with a fixed-angle feasibility gate. The caps were identical, but the optimizer performs its final line search before honoring the evaluation limit.

The distributed winner moved **59 donor centers by >.1**, changed 17 donor bearings by >2°, and changed 165 near-contact pairs vs the local-birth starting array, including the entrant contacts. Motion was real. Nevertheless, its fixed-width 16.987 proxy still had **0.01213 maximum pair penetration** and **0.00554 wall violation**. Its true final side misses 16.990 by **0.06821205**. The control winner moved 55 centers and changed 154 near contacts but was even wider. This retires the prescribed first-stage method, not the unrestricted n274 or n282 geometry.

## Replay

The inexpensive check below unpacks all 16 exact offer-byte streams from the archive **in memory**, checks their SHA-256, reruns the pinned decimal, pandas round-trip and pandas-default metric on all of them, then checks the aggregate. It does not rerun optimization. From g9-temp8 (or replace PYTHONPATH with the directory containing the pinned autoresearch/common evaluator):

    h=research_astra_solver/junction274
    PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=local_replay python "$h/check.py" | cmp - "$h/checks.json"

Recompute only the donor mask via `PYTHONPATH=local_replay python "$h/material.py" s6.csv`. Full two-CPU reproduction (run on a copy of the folder, because logs and outputs are overwritten): `sh "$h/run.sh" "$PWD/s6.csv" "$PWD/local_replay"`. Compiler/scipy/platform variations may alter nonlinear trajectories: original byte streams and checks are sealed. The two C++ kernels are source-identical copies of the repository's earlier recover29 overlap and corner456 SAT kernels; the SAT one is invoked only at zero bevel, i.e. real unit squares. No binaries or 65-/282-tile poses are included.

Files: plan.json; prepare.py, fit.py, run.sh, polygon.cpp, sat.cpp; material.py and material.json; preflight.json; arm_0.json and arm_1.json; check.py, checks.json, witnesses.tar.gz. Arm 0 is void-only, arm 1 distributed. No need to publish generated arrays, logs, loose CSVs or binaries.
