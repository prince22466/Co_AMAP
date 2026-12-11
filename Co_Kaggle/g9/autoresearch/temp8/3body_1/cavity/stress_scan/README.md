# Can stress curvature select a promising S13 size?

**No real candidate passed this screen.** All 24 groups had a positive curvature eigenvalue when *only the force-carrying contacts* were imposed. None of the tested curvature directions survived the other contacts **with an actual negative corrected side coefficient**. The official aggregate was not recomputed: there is no replacement group.

| Stage | Nominal | Tighter tolerances |
|---|---:|---:|
| Real groups with negative first-order side derivative | 0 / 24 | 0 / 24 |
| Groups with a positive eigenvalue in the loaded-contact space | 24 / 24 | 24 / 24 |
| Signed directions with zero support along the selected eigenvector | 73 | 73 |
| Signed directions with a feasible first-order ray and second-order LP result | 87 | 87 |
| Corrected results: positive / effectively zero / negative | 39 / 48 / 0 | 39 / 48 / 0 |
| Finite real-group tests triggered | 0 | 0 |

An example of the trap: n=145 produced the strongest unconstrained eigenvalue (1.09515), yet its best corrected second-order side coefficient was 0. The smallest coefficient on the whole panel was −4.88e−15 (n=82), numerical zero, not a shorter packing. At six sizes none of the sampled eigenvector directions yielded a nonzero feasible ray; this is **not** a proof those layouts are rigid. There were no unresolved projection/LP runs.

### What gets screened

* **Source:** the saved S13 groups, exact CSV SHA-256 `ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616`. No external poses. Rank hypothetical **0.01 unit** shorter seeds by normalized-side benefit after integer-frame additions and deletions. This is a ranking scenario, not an achievable saving. Exclude overlapping work; take the top 8, 4, 6, 6 within n ranges 5–54, 55–99, 100–139, 140–199. Selection and exclusions are coded independently of the curvature measurements. All 24 IDs and leverage values are in the receipts.
* **First-order gate:** for one incident separating face per tile pair, preserve every near-active vertex inequality and minimize the side derivative with bounded pose velocities. All 24 gave zero. Compute the curvature spectrum using this LP's dual loads, starting with all active contacts as equalities, then allowing unloaded ones to open.
* **Cone gate:** try both signs of up to three positive eigenvectors in each space (one near-null direction if none is positive). Orthogonally project the loaded-space directions to the full contact cone. If this collapses or becomes numerically unreliable, maximize signed directional support on the same cone in original coordinates; among vectors retaining 99.9% of that maximum, minimize total absolute speed. A zero support result rejects only **that direction**. Independent positive eigenspace combinations were not exhaustively optimized.
* **Second-order gate:** after normalization, check all first-order slopes; for vertices not already opening, minimize the side acceleration while allowing bounded accelerations of *all* centers and bearings (component limit 16). Rank by the resulting side coefficient, not the eigenvalue. The predeclared descent threshold is −1e−5. Repeat every size with the active-gap threshold tightened from 1e−6 to 1e−7 and the null-space SVD cutoff from 2e−7 to 1e−9. Only repeated signals trigger optional alternate ordering and finite official-metric refits on at most two real groups. None triggered.
* **Limits:** numerical local screen of a fixed contact branch and selected modes/acceleration bounds. It excludes neither a different branch nor a nonlocal or untested deformation. No global proof, no official submission and no new score.

### Controls and replay

1. A tilted 3×3 block with two loose corner tiles has zero first-order derivative and a corrected negative coefficient of −2.12132. Independently changing the block angle by 0.1 rad produces a complete legal control at **4.2214452962** instead of **4.2426408285** on the three pinned metric routes.
2. A 2×2 axis-aligned full tiling has no admitted shortening ray. A 4×4 boundary frame with a free interior square has three bilateral null modes; the best corrected coefficient is **zero** at both thresholds. The screen does not turn an irrelevant free movement into a predicted shrink.

From the G9 scratch tree (or supply the paths to the same dependencies as the sibling `buckle/` package):

```sh
sh research_astra_solver/stress_scan/run.sh \
  s13.csv research_astra_solver/stress_scan/replay local_replay
```

`scan.py` selects sizes, implements the support and curvature gates, runs controls, and writes receipts. `check.py` independently recomputes classifications/counts from those receipts. `summary.json` is the overall result, `scan.jsonl` contains all per-size signed rays and both tolerance passes, and `controls.json` includes the controls' pinned v20 results. Use one BLAS/HiGHS thread as in `run.sh`.

Independent replay produced the identical summary and verified that no finite refit was triggered.
