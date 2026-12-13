# Cooperative growth from Submission 13’s sub-15 donors

No unit entrant or score offer. Moving existing tiles **does** free measurable space, but not enough in the tested arrangements.

Start with the exact archived n=211 positions and bearings, center their box and add tiny parser clearance by dilating centers by 1.000002. Its original side is 14.9935496263; we test in side 14.999, where a full entrant would beat the n=212 fallback of 15. For the one alternate topology, n=209 has 112 nearly axis-parallel tiles and 97 near −18°; its dominant tilted part is different from n=211’s 135 near-axis and distributed ~−22° to −25° tiles (angle counts rounded to the nearest degree). The alternate 209→210 rung was tested at 14.969, below S13’s n=210 side 14.971210662.

For a proposed entrant region, all incumbent x/y centers, the entrant x/y and its side change simultaneously. Near pairs may switch separating face (mixed-integer SAT inequalities), changing which side carries a contact. The entrants’ bearings and all incumbent bearings are fixed per run. Incumbent movement budget per coordinate is 0.14 plus a Gaussian term of up to 0.46 around the prospective region (width 2.7). The entrant center can roam ±0.95 in either axis. Maximize its side up to one. A separate LP with the selected separation faces realizes the centers; a diagnostic tile smaller than one **never** counts or goes to v20. The quality gate for a full entrant is all three pinned v20 routes.

| Donor / entrant region | Frozen maximum entrant side | Mobile LP-realized side | Solver observation |
|---|---:|---:|---|
| 211, right wall | 0.67014 | 0.67827 | 17 s time limit; numerical upper 0.99983 |
| 211, top wall | 0.68116 | 0.70367 | Numerical upper 0.70368; 54 incumbents moved >0.01 Euclidean |
| 211, tilted interior | 0.57578 | none from solver | 22 s time limit, no returned incumbent; the frozen layout is still a lower witness |
| 209, wall | 0.76691 | 0.81076 | Numerical upper 0.81078; 205 incumbents moved >0.01 Euclidean |
| 209, alternate wall region / tilted entrant | 0.73383 | 0.76990 | Numerical upper 0.76991 |

An LP-realized partial entrant is not a physically completed tile, nor proof that every indicated donor movement was necessary. The two main partial outcomes were independently checked numerically against **all** walls and pair axes. For the 209 best, the LP used a 2e−6 smaller fractional side to avoid floating-point feasibility tolerance. These are bounded families, not a general impossibility result. Separate full-unit MIPs for n=211 allowed the entrant to roam the **entire** box at bearing 0° or the median non-axis donor bearing, and every incumbent to move ±0.18: both hit their 32 s limits without an incumbent. No infeasibility claim follows from those timeouts.

**Why ±0.18 is a poor next budget.** An independent conservative floating-point screen covers all center locations and all entrant orientations modulo 90°, while keeping the prepared donor bearings fixed. Bin the entrant bearing into 32 intervals. Every candidate contains a concentric square aligned with the interval midpoint and of side 1/(1+halfwidth), using radians and cos d+sin d≤1+d. For each spatial center cell, one original donor suffices to block it if all four SAT projections still overlap even after both moving that donor and ranging over the cell. The lower estimate is the smallest positive overlap divided by the projection’s L1 axis norm, minus the cell radius; the maximum over just four local donors is a conservative result. Refine near-worst center cells three times. Its worst estimated required maximum-coordinate displacement is **0.19157**; do not conclude that this displacement suffices. The benchmark uses ordinary double precision with a 2e−8 guard, not a formal interval-arithmetic certificate. It assumes tile bearings do not change; it does not rule out a reshaped or rotated cluster or different packing.

**Control.** Four deliberately inward-shifted axis squares in side 2.7086 block a free 45° entrant larger than 0.65054 at frozen centers; making them movable by ±0.16 admits all five unit squares. Pinned-v20 decimal, round-trip and default parsing all accept 2.7085994. The known target layout is not supplied to the solver. No real layouts are included as offers.

**Replay.** Set TEMP8_BASELINE to the pinned S13 CSV and put `Co_Kaggle/g9` and this draft’s `3body_1/seam` directory on PYTHONPATH for the pinned metric and `refit.checks`. Set OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1. Use NumPy and SciPy/HiGHS (1.17.0 measured). Run in a scratch directory; the scripts emit diagnostic files there.

    python /path/to/coop.py
    python /path/to/actual.py 211 14.999 1 17
    python /path/to/actual.py 209 14.969 0 23
    python /path/to/whole.py 211 14.999 32 axis
    python /path/to/mobility.py 211 14.999

The receipt preserves all five paired outcomes, both time limit outcomes, the control routes, and the per-bearing worst cells. Runtime-limited solver outcomes can vary by machine.
