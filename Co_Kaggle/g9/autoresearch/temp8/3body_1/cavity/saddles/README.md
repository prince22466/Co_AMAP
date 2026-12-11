# Transition states between packing basins: real n5 mechanism, no competitive advantage

**No score offer or production target.** A verified finite transition on a **smooth surrogate landscape** led from one physical n5 endpoint to a smaller one, but random basin hopping at the same gradient budget recovered the same short basin. At n10 random search did materially better. A surrogate saddle does not imply a collision-free physical path or stationary point of the exact official scoring function.

| Legal raw best endpoints | Initial | Index-one transitions anchored to initial basin | Matched random basin hopping | S13 |
|---|---:|---:|---:|---:|
| n5 | 3.0003662735 | 2.9157894008 | 2.9157894295 | **2.7071067812** |
| n10 | 4.0007694021 | 4.0007694021 (no qualified transition) | **3.7785633380** | **3.7071067812** |

Both arms used exactly 31,557/63,486 counted surrogate gradient evaluations at n5/n10. All conventional searches, Hessian finite differences, saddle audits and downhill descents count. Both arms share the same initial physical basin, full-size, fixed-bearing center safety LP and exact three-route endpoint verifier. This is gradient-call matching, not equal elapsed time: numerical linear algebra and per-endpoint verification differ between methods.

## How to qualify a transition

1. Optimize a smooth container pressure term and differentiably smoothed separating-axis/wall penetration penalties. Every full physical tile still has three pose components; the square box's center and axes define the fixed coordinate gauge, with width variable. No reference coordinates feed the experiment. Begin respectively from an independent axial 3+2 arrangement and an axial 3×3 plus an extra square, each deterministically jittered and relaxed. A strict numerical minimum check gates the common origin; a nearly free interior tile at n10 required a second relaxation at unchanged tolerances.
2. Kick the starting minimum in a low-mode signed direction plus a fixed random component, then follow the lowest curvature mode uphill and the others downhill using a trust-limited eigenvector-following Newton step. The 18 directions at each count have at most 55 iterations. This seeks a *finite* critical point away from the original minimum, not descent along local first-order contact slack.
3. Accept numerically as an index-one saddle only if the gradient infinity norm is below 2×10⁻⁷, λ₁<−9×10⁻⁴ and λ₂>2×10⁻⁵. Independently estimate the central-difference Hessian at two step sizes (2×10⁻⁵, 7×10⁻⁶); their operator-norm discrepancy plus 3×10⁻⁶ must be below the two eigenvalue margins. These are robust numerical diagnostics, **not interval-arithmetic certificates**.
4. Relax ±0.055 along the unstable direction. Require two distinct lower-energy numerical minima (D4/permutation-aligned RMS >.06), each with gradient <8×10⁻⁶, min eigenvalue >−4×10⁻⁶, and physical three-route legal endpoints. A transition counts as an escape from the origin only when one endpoint is within .045 RMS of it and one beyond .065. The common hardening LP operates only on saved physical endpoints; the smooth energy, surrogate saddle, and downhill path may contain overlaps.

At n5, 5 of 18 launches met the saddle/endpoint criteria; they are **repeats**, not five different transitions. Three rediscovered the original ↔ 2.9157894 basin; the other two connected the 2.9157894 and 2.9443709 basins. The original transition had a barrier about 0.000254929 in surrogate energy, unstable eigenvalue ≈−0.01185 and next eigenvalue ≈+0.0015. The 2.9157894 endpoint and random winner have isomorphic six-edge true near-contact graphs at all four cutoffs (10⁻⁵, .001, .02, .05). The *intermediate* 2.9443709 and original endpoints have isomorphic five-edge graphs through .02 but not .05, so distinct stable geometry need not mean a different tight contact topology. The random/saddle 2.9×10⁻⁸ width difference is not a useful new basin or score gain.

All 18 n10 launches exhausted 55 steps; the closest gradient was 3.41×10⁻⁷, not below the preset gate. We do not classify these near misses as saddles or an exclusion proof. The 265 completed random n10 hops returned a significantly smaller legal packing, though still wider than S13. No expansion of this lane.

## Replay

```sh
d=research_astra_solver/saddles
sh "$d/run.sh" s13.csv "$d/replay" local_replay
```

Files: `loss.cpp`, `test.py`, `check.py`, `run.sh`, `freeze.json`, `run_{5,10}.json`, `origin_{5,10}.csv`, `best_{saddle,random}_{5,10}.csv`, `transition_5_{0,2,8,13,16}_{0,1}.csv`, `checks.json`. Build the C++17 library locally, using the pinned metric. Trial timing differs on replay.
