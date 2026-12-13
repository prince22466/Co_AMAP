# n332: a 33-tile tree certifies which separations must change

**No score offer. A useful impossibility result:** S13's verified n332 side is **18.739455512003616**. Every packing keeping the 32 *specified signed pair separations* in `exact_replay.json` must have side **at least 18.73945551187014**, regardless of its centers or bearings. Those 32 edges form a single tree on only 33 of the 332 tiles; the four other certificate rows are mandatory box walls. The gap between this rigorous bound and S13 is less than 1.34×10⁻¹⁰. Reaching the test side of 18.739305512003614 therefore requires changing at least one of the listed pair separations. The same two tiles might still touch or separate along a different direction: this is not a statement that a physical graph edge must disappear or that n332 is globally optimal. Tile IDs refer to the current labeling.

**Construction and matched control.** The signed pair directions are initially chosen from the incumbent's separating axes, with each separating plane free to translate; all square corners matter. Constant-bearing center LP, finite ±8° bearing intervals (±0.32 coordinate displacement), and identical final exact-support projection were compared. The first per-edge secant relaxation predicted side 18.557084 and an eight-node split still allowed 18.583298. Those are optimistic, not legal packings. Exact-support fits could not improve S13; the best transport-protected output was 18.73945604419. In a planted four-tile checkerboard of 0°/12° squares, the finite-angle method improved the same fixed-normal center fit from **2.18605933 to 2.02310481**, both accepted on three v20 routes. An earlier all-four-at-12° fixture did not distinguish the methods and was discarded before the real n332 run.

**Why the stronger relaxation works.** For a vector u and square bearing θ, half-width is h(u,θ)=(|u·eθ|+|u·eθ⊥|)/2. A signed pair inequality is u·(cᵢ−cⱼ) ≥ h(u,θᵢ)+h(u,θⱼ). The weak relaxation gave different pair supports on the same tile freedom to shrink optimistically. The stronger screen uses one convex mixture of *actual bearing-support vectors per tile*, shared by all its edges. On each interval between support-quadrant cusps the relevant functions are concave. A common interpolation of the two neighboring cusp vectors is componentwise no greater than the true support for each edge, so the LP is a necessary relaxation even allowing *every* bearing. It gives a numerical lower side of **18.73945551006**. No shape growth or softened square is used to claim a legal packing.

**Exact certificate independent of the optimizer.** Round each specified normal once to a rational vector (integer components / 10¹²) and keep the *same* vector at both endpoints. Nonnegative integer multipliers on the listed 32 inequalities and four walls are sufficient. For each tile, the weighted sum of its support radii is a concave sinusoid between any adjacent supported directions, so its all-bearing minimum is attained with a local square axis parallel to at least one listed normal. At such a direction v the contribution of u is (|u·v|+|det(u,v)|)/(2‖v‖). `check.py` computes a lower bound with integer dot products, integer square roots rounded **up** for that denominator, and rational arithmetic. Any uncancelled center coefficients are bounded conservatively using 0≤center coordinate≤L. Replaying only the certificate yields the asserted bound with no trigonometric floating-point calculations, optimizer, or angle/potential-placement restriction. This proves a bound for the specified rational-normal tree, **not all separator choices**.

**Reproduce** from the scratch/export root containing `local_replay`, `seam` and S13:

```sh
dir=research_astra_solver/support332
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=local_replay:seam:research_astra_solver:research_astra_solver/compact
mkdir -p "$dir/replay"
python "$dir/go.py" s13.csv "$dir/replay"
python "$dir/shared.py" s13.csv "$dir/replay"
python "$dir/check.py" "$dir/replay/n332_certificate.json" "$dir/replay/exact_replay.json"
```

For the already saved certificate the last call alone (standard Python, no other dependencies) suffices. `control.json`, `result.json` retain the comparative LPs and exact three-route CSV receipts. All results are local; no submission.

Root independent replay matched the rational-certificate receipt and frozen n332 diagnostic witness bytes exactly.
