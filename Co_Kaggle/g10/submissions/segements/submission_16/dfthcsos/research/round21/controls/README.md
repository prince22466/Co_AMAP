# Core-width control and exact decoded support screen

Reduce the number of preserved rows per group from 24 to 21, giving the target-aware assignment ten available slots in each of 20 groups rather than seven. All other inputs match Round 20's [core-preserving experiment](../../round20/coupling/README.md). The same library and fixed initial shape are used; this is a geometry-width control, not a new library or an attempt that could pass all gates.

| Rank-capped fit at common shape | After five cold PSD sweeps | After ten total sweeps | Final assembled rank | Completed J8 T/pass |
|---|---:|---:|---:|---:|
| Frozen control (Round 20) | 2.339364564 | 2.257608184 | 300 | — |
| Core24 (Round 20) | 1.882366396 | 1.725327650 | 262 | 1,142 |
| **Core21** | **1.857650700** | **1.665789120** | 235 | **1,143** |

Core21 changes 196 rows across all groups, including 107 that appear only in the added atlases. It lowers E2 **3.45%** versus the best Round 20 compact diagnostic, and **26.2%** versus the equal-sweep stationary control. The wider swap preserved lookup headroom after native completion (1,263→1,143 T, Qangle 128), with all 81,920 dirty checks passing; normalized cost 107,539,536 at hypothetical λeff=52. No full chemistry pass and no official score. A more permissive geometry gets lower error by using *fewer* effective output channels. Rank 235 versus at least 290 needed is a separate diagnostic of how far this fitted candidate remains from the goal, not a bound on all possible coefficients for that geometry.

## Fast screen on actual decoded rows

Propagate exact symbolic sine/cosine zeros on the ordered tree; if a rotation reads from a live parent and a not-yet-reached child, there is no cancellation between two live inputs. In each group form the union of packed pair labels of its decoded orbitals. Mask the target to the union of these group squares. The norm on missing entries is a lower bound even with arbitrary signed coefficients on the entire mask. Also compute a looser cross-group-relaxed version. This is cheaper than iterative witnesses; use it before optimizing strongly sparse geometries. Dense candidates may pass the screen without fitting adequately. Float64 residuals at symbolic zero were below 8e-17 in these cases.

| Geometry | Exact grouped ordered entries | Grouped support floor (Ha) | Pooled support floor (Ha) |
|---|---:|---:|---:|
| R19 hybrid | 18,614 | 1.834451 | 1.322147 |
| R20 Core24 | 30,141 | 1.440461 | 1.227604 |
| R21 Core21 | 30,278 | 1.400064 | 1.248743 |

Thus no same-support refit of these rows can hit 0.020 Ha. The Core21 change raises useful *within-group* support even though its pooled support floor is worse than Core24. Either size or pooled rank alone can miss that behavior.

Run the Round 20 core recipe with `--core 21`, then native completion with `--check --js 8`, then the Round 18 exact refit with `--sweeps 5` on the completed archive. Input hashes are recorded in the corresponding receipts. For the structural screen:

    python -m unittest -v test_decoded_support
    python decoded_support.py S14.npz support.json R19-hybrid.npz R20-combined.npz R21-core21.npz

The separate [local rank audit](local-ranks.json) finds all twenty groups retain 31 numerically independent row features and an available 15 channels each. Core21 uses 289 local channels but only 235 survive when stacked, versus 300→262 for Core24. Most of the loss of active rank is therefore overlap across fitted group channels, not a row-space dimension limit inside individual groups. Any diversity pressure should act on assembled channels; maximizing local rank alone has already failed as a proxy. To reproduce, run `python local_rank.py S14.npz ranks.json Core21-final.npz Core24-final.npz frozen-final.npz`.
