# Global precedence orders: full-unit decoder works, cold discovery gate fails

**No score offer.** Two permutations describe a preferred traversal in x and y. Unlike a contact-front or an insertion solver, a decoder sweep moves **every tile** while maintaining a full-count output. The original source never supplies poses. The optimizer is inspired by the sequence-order idea in placement, not an implementation of the classical orthogonal rectangle sequence-pair theorem: here intervals may interlock obliquely and the two orders are decoded in alternating sweeps.

| Raw best side, 32 independent cold starts per arm | Fixed initial orders | Mutable orders | Re-sorted orders | S13 |
|---|---:|---:|---:|---:|
| n11 (recovery ≤3.92) | 4.013283 | 4.023455 | 4.012782 | **3.877084** |
| n18 (recovery ≤4.90) | 5.098164 | 5.099317 | 5.101224 | **4.822876** |

0/32 recovered at either count in any arm; all 192 raw finalists were accepted by three v20 routes, with **no repair or polish**. Mutable orders accepted 953/808 actual rank changes across the n11/n18 trials: median width improved from fixed 4.18052 to 4.08824 and 5.41782 to 5.31649, but neither a sub-grid solution nor a reason to run a production target emerged.

## Exactly what one sweep checks

At fixed transverse coordinates and bearings, the translations that cause two square interiors to overlap form the interior of their Minkowski difference polygon. Along the horizontal line at Δy, the **right** endpoint of that polygon is the least horizontal clearance needed when the second tile must appear to the right. Compute it from all positively facing normals of the two squares: min of `(h_ij − u_y Δy)/u_x` for `u_x>0`, where `h_ij = (1+|cos(θ_i−θ_j)|+|sin(θ_i−θ_j)|)/2`. When vertical projections cannot meet, no directed edge is necessary. A positive numerical clearance is included. This allows rotated squares’ world-axis boxes to overlap while their physical interiors remain separated.

Assign horizontal positions by a longest-path DP over **all** earlier-ranked tiles at the current y values and the left wall. Repeat along y using the independent vertical order and exact vertical slices. Fixed bearings and transverse centers make each such directed sweep exact in real arithmetic for its chosen order and anchoring; this is **not** a globally exact packing algorithm. Each sweep output is legal, but we do not claim a physically collision-free *interpolation* between two decoded layouts.

Synthetic control: three squares are rotated 45° with transverse coordinates 0, .4, .8. The rank order (0,2,1) provably saves .4 in horizontal span versus (0,1,2); naive bounding-box clearance is another 1.2 longer than the exchanged true geometry. All three archived controls verify independently. On 72 independent random rotated-square sweeps, a separate convex hull of all 16 pairwise vertex differences intersected with the required slice reproduces every resulting center within 3.24×10⁻⁶; it uses no SAT/support shortcut and omits the optimizer's positive margin. Every oracle control was legal through v20.

The cold arms share 16 jittered thinned grids + 16 uniform clouds, independently generated bearings, and all 3,072 annealing draws per start. Each full trial uses four alternating all-pair sweeps per proposal (plus two initialization sweeps). Only the mutable arm allows swaps, relocations and subsequence reversals. The second control re-sorts by current perturbed physical coordinates before each decode. The primary metric is the smallest true raw legal square width encountered. No external coordinates or upload.

## Replay

```sh
d=research_astra_solver/orderdag
sh "$d/run.sh" s13.csv "$d/replay" local_replay
```

Files: `order.cpp`, `trial.py`, `check.py`, `run.sh`, `freeze.json`, `proof.json`, `arm_{0,1,2}.json`, `best_{0,1,2}_{11,18}.csv`, `control_{1,2,3}.csv`, `checks.json`. Build the C++17 shared library rather than shipping a binary. Trial runtimes will differ on replay.
