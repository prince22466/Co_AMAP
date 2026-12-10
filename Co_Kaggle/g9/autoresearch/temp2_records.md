# Temp 2 handoff

## Best verified result

The best available portfolio scores **22.078702196586846** under the pinned Kaggle v20 metric. It is **0.028702196586845** above the 22.05 target and **0.000019434433717** better than `submission_8.csv`. The improvement comes from the public Boxed In layout for (n=864), which reduced the side from 29.848978106069126 to 29.84840685271659. The receipt covers 559 accepted packings and the official grid fallback for the other 441 sizes. [Boxed In source](https://www.kaggle.com/code/jazivxt/boxed-in-sub)

- [Best candidate CSV](temp2/best/candidate.csv)
- [Pinned v20 receipt](temp2/best/result.json)
- [Verified sides for all 1,000 sizes](temp2/best/submission_details.csv)
- [Exact delta and placement provenance](temp2/best/deltas.csv)
- [Chronological experiment records](temp2/run_notes.txt)

The handoff copy and its side table passed the same hash and score reconstruction checks as the original verified portfolio. Its candidate SHA-256 is `37edb0afc321ec76b81615c39cadcf613806344d68e0cd7c7d05aafe1f810c13`.

## Work completed

| Experiment | Scale and result | Records |
| --- | --- | --- |
| Kaggle GPU screening | Two Tesla T4s completed the pilot, large-size batch and four-level side sweep. They screened 11,520 starts, including 11,008 above (n=800), with zero certified gains. The queued rigid-group jobs were cancelled. | [Pilot](temp2/pilot/outputs-v3), [large-size batch](temp2/large/outputs), [side sweep](temp2/sweep/outputs) |
| SSH CPU and FQ | The eight-core quota completed the 64-start CPU pilot in 44.63 seconds. The first three FQ jobs attempted 225 starts, with 117 returned layouts and 108 timeouts. Later curved-band, reinsertion and variable-aspect trials yielded zero certified gains. The SSH host closed the connection during authentication in the final local round. | [SSH records](temp2/ssh), [curved-band follow-up](temp2/nearby_contacts/curved_survey), [regional runs](temp2/regions) |
| Family transfers and layer recombination | The layer sweep evaluated 229,071 pairs. The shell transfer tested 112 ranked starts and recovered 99 finite packings. Neither improved a reference side. | [Layer merge](temp2/layer_merge), [shell transfers](temp2/family_transfer/baseline) |
| New band constructions | Swept diagonal columns, independent column phases, V-shaped and L-shaped bands, and curved staircases. Four diagonal constructions came within one square at the test sides for (n=332,414,456,499). Numerical insertion and regional refills left the portfolio score unchanged. | [Diagonal trials and seeds](temp2/diagonal_columns), [regional refills](temp2/regions), [curved bands](temp2/nearby_contacts/curved_survey) |
| Contact and SAT search | SAT resolved all 48 original local pools under the same limit that left 45 integer programs timing out. The original and contact-enriched pools produced zero valid insertions. Larger strips remained harder, with 23 of 24 wide searches reaching the time limit. Separating-face changes ran 45 additional starts and produced zero portfolio gains. | [SAT results](temp2/regions/contact_sat), [wide strips](temp2/regions/band_sat), [separating-face trials](temp2/contact_switch/first) |
| Rectangular compositions and large donors | Straight cuts and five-region compositions covered 999 sizes. A holdout run supplied 48 v20-valid full-count starts. The 169 published large donors gave 225,408 translated crop trials, followed by 109,956 finer orientation trials and 160 reinsertion starts. None yielded a shorter portfolio layout. | [Rectangular compositions](temp2/rectangle_composition), [large donor trials and provenance](temp2/large_donors) |
| Public-source refresh | Screened and credited public geometry against the verified side table. One Boxed In group at n=864 passed v20. The two newest public notebook runs were still executing at the last status checks before wrap-up. | [Public screening](temp2/frontier_refresh), [latest public run listing](temp2/frontier_refresh/late_1207/after_crops/kernels.csv) |

On the 36 large-size puzzle rounds, GPU screening took a median **5.08 seconds for 256 starts**, and CPU ranking and refinement took a median **13.92 seconds** per round. CUDA made broad screening practical. The timings measure different stages of the pipeline, and these runs provide no same-workload CPU versus GPU benchmark. [Trial outputs](temp2/large/outputs)

## Most promising continuations

1. **Start with (n=730) and optimize the structure around the tilted band.** The verified alternate seed has side 27.513196862125, about 0.001358 above the incumbent. The unpolished rectangular seed has a width of 27.52081066 and a height near the incumbent. That suggests trying to rebuild the upright rows against the retained tilted geometry, using several lattice phases and exact matching to preserve compatible squares. This specific row exchange is an untested direction. Matching the reported side 27.49847595 could save about 0.00137149 across five sizes after border lifts and deletions. The projection uses reported lengths, so a coordinate witness is still needed. [Verified alternate seed](temp2/rectangle_composition/n730_refined_seed.csv) · [Leverage ranking](temp2/family_leverage.csv)
2. **Generate different full-count starts for (n=332,414,456,499).** Keep the one-short layouts as controls. Change the staircase joint, column lengths, or band endpoint geometry before another quench. Repeating the same local insertion pools or increasing the budget on the same starts has weak support from these trials. The best new (n=414) FQ geometry ended about 0.00131 above the incumbent. [One-short seeds](temp2/diagonal_columns/insertion_seeds.csv) · [FQ trial outputs](temp2/ssh/fq_first)
3. **Rank a batch by total score leverage and seed diversity before spending compute.** Shortening a side by ΔL saves ΔL/√n, and a good root can improve several sizes after exact lifts or deletions. Large n is worth targeting when the reported gap or the propagated gain is large. Use the GPU for the broad pass and promote a varied set of near-feasible shapes to CPU refinement and v20. [Reported frontier](common/records/2026-12-07/frontier_targets.csv) · [Leverage script](temp2/family_leverage.py)

## Reusable tools

| Tool | Useful entry points |
| --- | --- |
| [Official scorer](common/score_official.py) and [delta merger](common/certify_deltas.py) | `verify` checks one group, `load_reference` validates the CSV and receipt, and the CLI verifies proposed replacements before producing a new portfolio. The [pinned metric](common/metric_v20.py) provides the scoring source. |
| [CSV and geometry helpers](common/geometry.py) | `groups`, `bounds`, `side`, `grid_side`, `write_rows` preserve or measure the common group format. |
| [CPU polishing](common/polish.py) and [native pressure kernel](common/cpp/pressure.cpp) | `normalize`, `spans`, `pair_geometry`, `add_clearance`, `linear_step`, `try_step`. The sequential LP supports HiGHS dual simplex and interior point. `Pressure` in [search_gpu.py](temp2/search_gpu.py) wraps the same C++ overlap-gradient code. |
| [C++ packing geometry](common/cpp/packing_geometry.hpp), [crop windows](common/cpp/crop_windows.hpp), and [bipartite matching](common/cpp/layer_matching.hpp) | Use `conflict` for overlap checks, `visit_crop_windows` and `extract_crop` for translated crops, and `Matching.independent_set` for compatible unions of two individually valid layers. |
| [Contact geometry](temp2/contact_sites.py) and [SAT selection](temp2/packing_sat.py) | `centers_at_contacts` generates candidates from analytic boundary intersections. `select` checks the resulting finite conflict graph with optional exchange limits. The [pinned Windows dependency](temp2/regions/sat_requirements.txt) reproduces the solver setup. |
| [Kaggle reference notebook](common/squares-in-squares-gpus.ipynb), [packager](temp2/prepare_kaggle.py), and [CUDA kernel](temp2/relax.cu) | Reuse the competition attachment, input hash checks, batched GPU search, and CPU certification pipeline. [SSH runner](temp2/ssh/cpu_pilot.py) and [FQ runner](temp2/ssh/fq_search.py) cover CPU-only experiments. |

Run the delta verifier from the project root. With no alternatives, this checks the packaged reference and writes a new receipt. Append one or more candidate CSV paths to evaluate replacements.

```powershell
python -m autoresearch.common.certify_deltas `
  --baseline autoresearch/temp2/best/candidate.csv `
  --baseline-report autoresearch/temp2/best/result.json `
  --baseline-sides autoresearch/temp2/best/submission_details.csv `
  --output-dir autoresearch/temp3/verified
```

The Python dependencies and native build instructions are in the [shared tools README](common/README.txt). Keep generated trial artifacts with their run so the results stay traceable.
