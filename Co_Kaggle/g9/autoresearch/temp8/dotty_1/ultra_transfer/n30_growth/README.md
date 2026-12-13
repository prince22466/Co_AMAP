# Temp 8 n29 → n30: cooperative growth with a traveling area deficit

**No score offer.** All **40** final n=30 witnesses pass all three local pinned v20 parser routes, but none beats 6.0. Best exact side **6.0000000500**. No GitHub writes or Kaggle upload. S13 n=29 with side 5.9338334627 is a distinct, tilted donor outside the earlier exactly-25-axis analysis.

## Experimental comparison
Checksum-pinned S13 input: ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616. After centering the same donor in a side-5.995 box, bisection and polygon Minkowski subtraction find small entrants at sampled bearings. The best centered sampled frozen bracket is 0.8309154277–0.8309156659. This does not optimize the donor's translation inside the box. Sampled orientations and first-point extraction are used as seeds, not as the global proof.

All centers and bearings are free during fitting. Unit pair feasibility uses all separating axes with support that accounts for each tile's current side. The two gradient classes (bearing derivatives and translations) are checked against central finite difference; final output contains only true unit squares and uses independent pinned scoring. The best few residual minima are polished via all-position LP with frozen bearings and explicit pairwise separating faces. Residual optimization and guard are not official score claims.

* **Direct**: full-size newcomer immediately, with restarts and seed-controlled perturbations.
* **Monotone growth**: the newcomer grows gradually; after stalls the same defect can be shaken, but its identity is fixed.
* **Adaptive transport**: following a stall, move the missing area d to a current neighboring blocker over feasible intermediates. Sizes sqrt(1−d(1−u)), sqrt(1−du) conserve the two participants' total area at every handoff. No tile is deleted.
* **Forced handoff**: explicitly attempt at least one initial transfer before growth, using nearby faces, to exercise the mechanism even when the stall-trigger rarely reaches it.
* **Warm handoff plus squeeze**: paired direct/forced starts in side 6.04; after growth, run full-size squeeze refits at four decreasing side widths ending at 5.995. Paired starts are identical but exact evaluations differ because arms have different stopping/convergence behavior; do not conclude equal-cost dominance.

| Test | Result |
|---|---|
| Solid synthetic frozen 3×3 donor + entrant, exterior seeds | No recovery below 3.78 in 21 trials; grid-4 basin. All possible unit centers are inside the solid centered donor block. |
| Compressed synthetic pinwheel with frame, default exterior seeds | Also no recovery in 21 trials. Global largest pocket is the wrong starting point. |
| Same pinched synthetic frame, separately windowed internal cavity | All 18 ordinary trials <3.78; best direct 3.7359505178, growth 3.7086275494. The central 45° entrant starts at only 0.46259863, and the fixture moved the four corner donors 0.19 inward on each axis from a known construction. No fitting coordinates are imported. |
| Windowed forced handoff | 6/6 completed a transfer and passed; best 3.7113862095. |
| Real S13 n29 at 5.995 | 7 distinct initial cavities × 3 arms. Best exact 6.000000050000002 (direct); growth and adaptive transport end numerically on the same grid plateau. Adaptive transport completed only one handoff. Donor center movement up to 0.646855, so the donor was not frozen. |
| Real S13 n29, forced at 5.995 | 7 attempts, one completed handoff; best 6.000000050000009. |
| Real S13 n29, warmed and squeezed | 6 matched cavities × 2 arms. 6/6 forced starts completed a handoff, but both arms tied at 6.000003863192523. |

Do not treat the toy's deliberately windowed initial cavity as blind overall discovery. The matched negative on the unwindowed control tells us the initial site family matters. No variant tested here merits multiplying restarts; different continuations or unrestricted packings remain possible.

## Independent continuous frozen bound and minimum necessary movement

Let F be the greatest side of any square inserted among the **fixed centered** S13 n29 donor in the box at side 5.995. At each center and bearing of a finite net, the largest insertable side in that fixed pose family is calculated by taking the minimum of the wall bound and the per-donor max over the four normalized separating axes. Each pair face is a linear upper bound on the candidate's side. This calculation is independent of GEOS overlay. With 148,225 centers on pitch 1/64 and 32 bearings spaced by π/64 up to a quarter turn, its maximum is 0.8280812754.

For an arbitrary feasible square of side R, choose the nearest tested bearing. Angular similarity permits carving out a square of side at least R/(cos(π/128)+sin(π/128)) at this bearing and same center. Move its center to the nearest grid point; shrink it by 2 times that displacement's Euclidean norm (at most sqrt(2)/64) and the displaced square is still contained. The finite net therefore upper-bounds R by (net max + sqrt(2)/64 + 1e−8 floating guard)·(cos(π/128)+sin(π/128)). The result is **F ≤ 0.8707867362** (analytic envelope; guarded double SAT, not formal interval arithmetic). Uniformly rotating/repositioning the frozen donor to enlarge its cavity is not included in F.

For center displacement b and folded bearing change t of any donor square, every point of the old square is within b+sqrt(.5)|t| of the corresponding point on the new square. If D is the maximum of this expression across all donors and a full unit square fits the deformed layout, the same square shrunk by 2D is disjoint from the previous donors: every interior point of the smaller square has distance >D from the larger square's boundary, so cannot belong to an old donor. Thus D ≥ (1−F)/2 ≥ **0.06460663** for a full insertion relative to the centered reference. This puts a scale on the motion some donor must undergo, but the measured larger motions still did not find a win.

The proof is checked with a solid synthetic 3×3 donor and coarse net: max finite 0.3772, conservative continuous upper 0.4416, consistent with sampled GEOS 0.39 and no feasible unit. No shape optimization is used in this independent net.

## Reproduce from Co_Kaggle/g9

    export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    python -m autoresearch.temp8.dotty_1.ultra_transfer.n30_growth.cooperative control /tmp/control.json --N 20 --trials 7 --budget 4200
    python -m autoresearch.temp8.dotty_1.ultra_transfer.n30_growth.cooperative planted /tmp/planted.json --N 20 --trials 7 --budget 4200
    python -m autoresearch.temp8.dotty_1.ultra_transfer.n30_growth.cooperative windowed /tmp/windowed.json --N 20 --trials 6 --budget 4200
    python -m autoresearch.temp8.dotty_1.ultra_transfer.n30_growth.cooperative windowed /tmp/windowed_forced.json --N 20 --trials 6 --budget 4200 --arms forced
    python -m autoresearch.temp8.dotty_1.ultra_transfer.n30_growth.cooperative n30 /tmp/n30.json --N 28 --trials 12 --budget 5800
    python -m autoresearch.temp8.dotty_1.ultra_transfer.n30_growth.cooperative n30 /tmp/n30_forced.json --N 28 --trials 12 --budget 5800 --arms forced
    python -m autoresearch.temp8.dotty_1.ultra_transfer.n30_growth.cooperative n30 /tmp/n30_warm.json --L 6.04 --squeeze-to 5.995 --N 20 --trials 7 --budget 4300 --arms direct,forced
    python -m autoresearch.temp8.dotty_1.ultra_transfer.n30_growth.frozen_bound /tmp/frozen-bound.json
    python -m autoresearch.temp8.dotty_1.ultra_transfer.n30_growth.audit /tmp/n30-growth-audit.json --receipts /tmp

`audit.py` independently reconstructs decimal CSV, repr(float) and the normal pandas reserialized CSV, then directly invokes checksum-pinned scorer v20. It checks every saved witness and emits per-arm counts, best sides, and receipt SHA-256 digests in `audit.json`. This is a local individual-group audit, not a whole submission or server evaluation.

**Portability.** The listed commands assume the dot's Temp 8 scratch layout where `submission_13.csv`, `dotty_1/` and `autoresearch/common/` appear together. In a repository checkout put both the g9 folder (parent of `autoresearch/common`) and Temp 8 folder (parent of `dotty_1`) on PYTHONPATH; supply the path to the exact pinned file with `--baseline` on n30 and frozen-bound runs. GEOS shared library (`geos_c`), Python NumPy, SciPy, pandas, and the pinned scorer notebook are required. No package install, side data, or session state is otherwise needed.
