# A fixed-angle global construction at n=219: real packing, no offer

Can a packing be recovered from cells in one angular window that the covering proof left open? At **2.978709453°** (tan(θ/2)=13/500, or its mirror), the method placed **202** unit squares in side **14.9899990000**. All three pinned v20 parser routes accept it. This beats a freshly generated 196-square, straight-row control at that same bearing and side, but it does **not** solve n=219. At n=202, Submission 13 already has side **14.7243727091**: the new packing is worse by **0.2656262909** in side. It is not a score improvement or a submission.

| Test | Result |
|---|---|
| Five-square constructive control: t=2/5, side 2.89, no seed coordinates | Five selected cells and four selected diagonal separating axes. Unlifted cell centers rejected by v20; after continuous LP, all routes accept side 2.889999 (grid fallback 3). |
| Target 219, fixed t=13/500, side 14.990, zero clearance | On 225 possible center cells and 392 diagonal axis choices, HiGHS reported infeasible after 69.5 s of 75 s allowed. **Floating-point solver status, not a proof of impossibility.** No interval or mixed-angle claim. |
| Maximize count with 5e−7 clearance, same grid and angle | 65 s time limit, legal incumbent 202, solver-reported upper bound 218, gap 7.92%. Independent continuous LP realized the selected cells and 326 diagonal axes. Optimal count unknown. |
| Independent checks | A fresh sliding-row construction placed 196; integer-weighted cell cover proves at most 220 at this angle without a padding assumption. This rational upper bound does not exclude 219. |

**How it works.** In tile coordinates equally oriented unit squares cannot share a half-open unit grid cell. Enumerate every cell intersecting the rotated allowable center square (not just center points), select whole cells with 0/1 variables, and optimize continuous offsets in both axes. Cells sharing an edge require separation on that axis when occupied. Diagonal neighbors can separate in either axis: a binary variable selects which. Wall constraints use the actual rotated square. An independent LP fixes the occupied cells and chosen separating axes, then lifts the offsets to concrete centers for pinned-v20 evaluation. Every admissible center belongs to a cell: no straight rows, lattice positions, fixed templates, or imported coordinates are assumed. All tiles still share **one fixed bearing**.

For a geometric illustration, a full unit-height strip with 15 centers needs horizontal span at least 14 in the tile frame. Since c Δx+s Δy≤L−c−s at t=13/500 (using the model's reflected frame), the rightmost center must lie at least (14c−(L−c−s))/s=1043169/1300000≈**0.80244** below the leftmost. This explains why moving centers inside a cell matters; it is not itself a count exclusion.

**Reproduction.** Use Python with NumPy, SciPy (measured with 1.17.0), and the same project refit.checks pinned-v20 environment as earlier Temp8 diagnostics. Add the directory containing refit.py and its normal dependencies (seam, local_replay, analytic, interlace, lattice, growth in the research checkout) to PYTHONPATH. Set OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1. The input and output metrics are recorded in diagnostic.json; elapsed time and time-limited incumbent can vary on other computers.

    python global_lift.py 2.89 2/5 5 1 1 3 15 control
    python global_lift.py 14.990 13/500 219 1 0 0 75 feasibility --guard 0
    python global_lift.py 14.990 13/500 219 1 0 0 65 cardinality --maximize

The companion fixed_upper.json.gz replays with the previously published pure-stdlib certificate.py and needs no solver. No claimed packing coordinates are released as a new offer.
