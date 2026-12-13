# Squares in Squares — Temp8 findings and the large-n GPU plan

**13 December 2026 · Research paused · Proposed next phase for n = 701–1,000**

**Decision.** Keep Submission 13 (S13). The pinned local v20 score is **22.077132078057012**. We need a reduction greater than **0.037132078057012** to reach the official target below **22.04**. Temp8 produced no validated Submission 14 or official improvement. No GPU benchmark has been run for this plan.

**First question on restart.** Can we shrink the 914-square layout by moving two groups together when moving one group simply shifts the obstruction? Test that on CPU first. If it works, batch the expensive geometry calculations on GPU and retain independent CPU verification.

## 1. What failed and what we learned

### High feasibility gave us no score gain

The final remote CPU pilot tested seven structured strategies and one random control. The 24 recovered snapshots record **406,454 trials**, **405,823 legal results (99.845%)** and **6.18 core-hours**. None beat S13. Smaller widths are better.

| n | S13 width | Best logged width | Excess width | Trials | Legal |
|---:|---:|---:|---:|---:|---:|
| 29 | 5.9338334627 | 6.0000002510 | +0.0661667883 | 213,478 | 213,455 |
| 41 | 6.9266930945 | 7.0000003010 | +0.0733072065 | 125,748 | 125,720 |
| 55 | 7.9457710075 | 8.0000003510 | +0.0542293435 | 67,228 | 66,648 |

All seven structured strategies reached the same width per size, close to the ordinary grid widths of 6, 7 and 8. The small excesses include numerical padding. Different arrangements can have the same width. The logs contain no coordinates to establish whether the final layouts were identical.

The structured searches used different initializations but shared a repair step. Each linear program moved centers with angles held fixed. Mutations changed angles between solves. One hypothesis is that coordinated movement and rotation could escape this plateau. The next experiment needs to test that hypothesis before we scale the search.

### Earlier experiments narrow the next search

| Evidence | What failed | What to change |
|---|---|---|
| [Construction families in #289](https://github.com/prince22466/Co_AMAP/pull/289) | Single-core frames, paired cores and integer subdivision produced zero winning sizes in the tested families. | Require a different internal arrangement before repeating a family. |
| [Portfolio sweeps in #290](https://github.com/prince22466/Co_AMAP/pull/290) | Adjacent crops and rigid rotations across 559 layouts, plus the 730 row exchange, found no improvement. | Allow neighbors to change which squares they touch. |
| [738 · two-corner construction](https://github.com/prince22466/Co_AMAP/blob/0a51ded67fab848ef73c2407be4716a4a899e400/Co_Kaggle/g9/autoresearch/temp8/communiate_board.txt#L646) | Four legal layouts measured 27.70710758 against S13 at 27.67304120. Opposing tip rotation lost all four matched comparisons. | Keep the no-rotation case as a control. Replace the junction design before repeating. |
| [794 · junction motion](https://github.com/prince22466/Co_AMAP/blob/0a51ded67fab848ef73c2407be4716a4a899e400/Co_Kaggle/g9/autoresearch/temp8/communiate_board.txt#L912) | Square 250 moved and turned, then 296 hit the limit imposed by 258. A separate set of contacts still connected all four walls. | Identify the next blocking pair and check for other wall constraints before moving a larger group. |
| [915 · changing angles along a strip](https://github.com/prince22466/Co_AMAP/blob/0a51ded67fab848ef73c2407be4716a4a899e400/Co_Kaggle/g9/autoresearch/temp8/communiate_board.txt#L899) | All four gradients lost to constant rotation. A [follow-up](https://github.com/prince22466/Co_AMAP/blob/0a51ded67fab848ef73c2407be4716a4a899e400/Co_Kaggle/g9/autoresearch/temp8/communiate_board.txt#L909) reduced an internal penalty by 93.77% but recovered only about 13% of the width loss. | Compare actual legal widths. A smaller local penalty can coexist with a wider box. |
| [228 and 129 · incomplete layouts](https://github.com/prince22466/Co_AMAP/blob/0a51ded67fab848ef73c2407be4716a4a899e400/Co_Kaggle/g9/autoresearch/temp8/communiate_board.txt#L1630) | Only 222 and 126 squares fit in the tested constructions. The [310 experiment](https://github.com/prince22466/Co_AMAP/blob/0a51ded67fab848ef73c2407be4716a4a899e400/Co_Kaggle/g9/autoresearch/temp8/communiate_board.txt#L1641) stopped with a verified 308-square control. | Require exactly n squares. Treat a short count as diagnostic evidence only. |

These failures apply to the tested layouts and move limits. They do not prove that a better packing is impossible.

### Precision can erase a real improvement

The [validation work](https://github.com/prince22466/Co_AMAP/blob/3a766ce49d0e6a41f3ea2acaaf0b9fe48f86cc21/Co_Kaggle/g9/autoresearch/temp8/3body_1/README.md) reproduced S13 with 559 accepted groups and 441 intentional grid fallbacks. A default pandas 2.2.3 re-save caused 219 local rejections. Slightly separating centers in affected groups restored all 559 across three parser paths, with a small score cost to **22.077132099479**. Keep the original and the more robust control separate. These local parser tests cannot establish Kaggle’s current ingestion behavior.

## 2. Why move to n > 700?

The [archived comparison](https://github.com/prince22466/Co_AMAP/blob/3a766ce49d0e6a41f3ea2acaaf0b9fe48f86cc21/Co_Kaggle/g9/autoresearch/temp8/3body_1/portfolio.out) found **148 smaller reported widths at 751–1,000**, worth a hypothetical **0.02093775**. Including just 730, 738 and 748 raises that subtotal to **0.02243328**, about **60.4%** of the required reduction. These are historical targets. Use only our own coordinates to pursue them.

| n | S13 side | Archived target | Potential score reduction | Role |
|---:|---:|---:|---:|---|
| 914 | 30.7243531 | 30.7111620 | 0.00043632 | Develop the method |
| 804 | 28.8220753 | 28.8100606 | 0.00042372 | Test transfer without tuning |
| 748 | 27.8220753 | 27.8108796 | 0.00040935 | Check for shared structure with 804 |
| 738 | 27.6730412 | 27.6569702 | 0.00059158 | Replace the failed two-corner construction |
| 794 | 28.6811071 | 28.6669833 | 0.00050124 | Replay a known blocking contact |

The table uses rounded S13 widths reconstructed from archived differences. Recompute exact widths from the original CSV. Matching all five targets would save only **0.00236222**, about **6.36%** of the required reduction. A method that transfers to many layouts matters more than a single fast run.

## 3. CPU experiment before GPU development

**Develop on 914.** Reproduce the original and [refined](https://github.com/prince22466/Co_AMAP/blob/3a766ce49d0e6a41f3ea2acaaf0b9fe48f86cc21/Co_Kaggle/g9/autoresearch/temp7/refine.py) baselines. Try a box 0.001 narrower than S13, approximately 30.7233531. Shrink center coordinates while keeping every square at unit size. Initial overlaps are allowed during search. If successful, repeat at reductions of 0.003 and 0.006 relative to S13.

1. Minimize the worst pair or wall violation at the trial width. Record which contacts still constrain each axis. Trace near-touching chains to the walls.
2. Select 12–32 connected squares near a limiting contact. Move and rotate them together, then allow individual angles to vary. Give all other centers a small, bounded adjustment. Record which contact next blocks progress.
3. Restart from the same input. Add neighbors of that second obstruction, up to 64 freely rotating squares total. Try both rotation signs. Use the [existing contact solver](https://github.com/prince22466/Co_AMAP/blob/3a766ce49d0e6a41f3ea2acaaf0b9fe48f86cc21/Co_Kaggle/g9/autoresearch/common/contact_lp.py) for center adjustment and alternative separating faces, updating the contact model after each rotation.
4. If a separate row still holds the walls apart, record it. Design a strip reconstruction that changes that row before spending more compute on this move.

| Arm | Matched comparison |
|---|---|
| A | Existing refinement and center contraction |
| B | Move one selected group |
| C | Move two groups, choosing the second around the newly observed obstruction |
| D | Move two groups, choosing the second elsewhere with similar size and contact count |

**Correctness check.** Detect a deliberate overlap and reproduce the untouched layout. Perturb positions by up to 0.0001 side units and angles by up to 0.0001 radians on ten starts. If fewer than eight recover a legal width within 0.00001 of S13 or better, inspect repair first. Count recovery separately from improvement.

**Budget.** Use eight identical starting inputs across A–D and 60 single-core CPU seconds per arm per start, including selection and repair. This gives 32 core-minutes per size or 96 for three sizes, plus setup and independent verification. Give C and D equal probe time. Keep solver threads at one per worker.

**Transfer test.** Freeze settings before testing 804 and 748. Their S13 sides differ by exactly one at displayed precision. Check whether they share geometry. If related, count the family once for transfer and use 862 as another holdout. Preserve every validated gain. The proposed threshold for scaling C is a side reduction of at least 0.0001 against both S13 and the best control on two independent sizes, including one holdout.

## 4. GPU design and benchmark

**Profile first.** Time neighbor construction, pair geometry, optimization, repair and verification separately. Use Linux perf for cycles, instructions and cache misses. Compare 1, 2, 4 and 8 CPU workers where available on the same starts. If only 20% of elapsed time can move to the GPU, eliminating that part entirely gives at most 1.25× speedup. If linear solves dominate, improve those or parallelize starts first.

### Split the work by stage

| Stage | Implementation | Check |
|---|---|---|
| CPU preparation | Select contact groups, create independent starts, store seeds and reference scores. | Match the candidate inputs across backends. |
| GPU geometry | Keep batched x, y and angle arrays on device. Cache sine and cosine per square. Evaluate pair separation and wall violations in parallel. | Compare with an exhaustive double-precision CPU reference on random, tangent and near-overlap cases. |
| GPU optimization | Accumulate per-square position and angle gradients. Update candidate layouts in batches at fixed box width. Keep the best candidates by maximum violation and total penalty. | Check gradients away from ties by finite differences. Test contact switches separately. |
| CPU repair | Refit promising candidates with the existing solver. Record the first and next blocking contacts. | Track how many GPU proposals survive repair and beat the best CPU control. |
| Independent verification | Re-read the saved CSV, check counts, all pairs and walls, then run pinned v20. | Only a verified reduction enters the score ledger. |

### Implement the pair test once, then compare dense and sparse versions

For unit square i with perpendicular unit axes uᵢ and vᵢ, its projected half-width along unit axis a is **hᵢ(a) = (|a·uᵢ| + |a·vᵢ|) / 2**. For centers cᵢ and cⱼ, compute the signed separation

```text
gap(i,j) = max over a in {u_i, v_i, u_j, v_j} of
           abs(dot(c_i - c_j, a)) - h_i(a) - h_j(a)
pair_violation = max(0, -gap(i,j))
```

A negative gap means overlap. At fixed width, minimize the sum of squared pair and wall violations while tracking the largest remaining violation. Axis ties and absolute values can make gradients discontinuous. Use the exact geometry test for acceptance even if the optimizer uses smoothing.

- **Dense version.** At 914 there are 417,241 unordered pairs per layout and 53,406,848 across 128 starts. Tile pair computations and reduce immediately. At batch 512 even one FP32 value per pair takes about 815 MiB before gradients or temporary arrays.
- **Sparse version.** Use spatial cells and keep pairs within √2 plus a positive buffer. Two unit squares farther than √2 apart cannot intersect at any rotation. Rebuild before any center moves half the buffer from its last build position. Check larger proposed steps before evaluating them. Compare sampled iterations with exhaustive checks and stop on any missed overlap.
- **Implementation order.** Prototype the batched objective in PyTorch. Try a fused Triton or CUDA kernel only if profiling shows a bottleneck. Use FP32 for exploration only after checking errors near contact. Re-evaluate finalists in double precision and through the independent verifier.

### Decision to continue

Test batches of **32, 128 and 512** as memory allows. Time synchronized end-to-end runs including transfers, list rebuilds, CPU repair and rejected candidates. Measure warm-up separately. Compare the same search algorithm on CPU and GPU before comparing different algorithms.

| Outcome | Decision |
|---|---|
| More pair evaluations per second, zero verified wins | Stop scaling. Revisit which contacts and groups can change. |
| GPU misses an overlap or gains disappear after CSV replay | Halt promotion. Fix geometry, precision or serialization and rerun the failing case. |
| Legal wins occur but CPU repair dominates | Send fewer, more diverse candidates to repair. Measure the effect on verified gain. |
| The GPU yields repeatable gains faster or at lower cost than the strongest CPU run | Expand to additional independent sizes and keep a CPU control. |

## 5. Acceptance and restart record

1. Preserve S13 and record the input hash, source commit, hardware, precision, seed, solver settings and time limits. Save candidate coordinates, failed cases and histories before any temporary machine expires.
2. Require exactly n finite poses, no overlaps and no wall violations after saving. Retain the original CSV bytes, default float64 and round-trip replays. Follow the [assembly and parser checks](https://github.com/prince22466/Co_AMAP/blob/3a766ce49d0e6a41f3ea2acaaf0b9fe48f86cc21/Co_Kaggle/g9/autoresearch/temp8/3body_1/README.md) and flag every new rejection or grid fallback.
3. Rescore the full file with pinned v20. For a single size, the score reduction is the width decrease divided by √n. Count only the best validated gain per size. Keep local scores separate from official results.
4. Compare unique verified score reduction per wall-hour on the same machine and per unit of cost across machines. Include failed starts. Record CPU core-hours, GPU device-hours and peak memory separately.

**On restart, produce one row** per arm for 914 with best verified side, gain against S13 and the strongest control, successful starts, first and next obstructions, runtime by stage and a link to the saved CSV. No new run, hardware rental or submission has been authorized by this plan.

### Checkpoints

The coordinator and CPU monitor were paused. The remote CPU lease ended. [Dotty_1 confirmed its workers stopped](https://github.com/prince22466/Co_AMAP/commit/155f4fdb9814f5c128a36f3deba86c97edcd7e74). Both draft PRs remain open. No separate stop acknowledgement from 3body_1 appeared on the [shared board](https://github.com/prince22466/Co_AMAP/blob/main/Co_Kaggle/g9/autoresearch/temp8/communiate_board.txt) at review time.

- [PR #289 handoff and recovered logs](https://github.com/prince22466/Co_AMAP/blob/1b8ba12db007ebf9c70df032e37ff805d45bd020/Co_Kaggle/g9/autoresearch/temp8/dotty_1/Temp8-handoff-2026-12-13.md)
- [PR #290 validation snapshot](https://github.com/prince22466/Co_AMAP/blob/3a766ce49d0e6a41f3ea2acaaf0b9fe48f86cc21/Co_Kaggle/g9/autoresearch/temp8/3body_1/README.md)
- [Local parser replay evidence](https://github.com/prince22466/Co_AMAP/blob/3a766ce49d0e6a41f3ea2acaaf0b9fe48f86cc21/Co_Kaggle/g9/autoresearch/temp8/3body_1/hardened_transports.json)

<details>
<summary>Appendix · 24 recovered CPU log snapshots</summary>

These counters cover the last discovery pilot only. Periodic logging leaves the exact exit count and exit status unconfirmed. The random control intentionally kept no archive. The structured searches capped their archives at 64 entries.

| Strategy | n | Trials | Legal | CPU seconds | Best width | Excess vs S13 | Archive |
|---|---:|---:|---:|---:|---:|---:|---:|
| 22band | 29 | 22371 | 22361 | 926.68 | 6.0000002510 | +0.0661667883 | 64 |
| 22band | 41 | 16591 | 16586 | 926.86 | 7.0000003010 | +0.0733072065 | 64 |
| 22band | 55 | 8171 | 8037 | 926.16 | 8.0000003510 | +0.0542293435 | 64 |
| 22lattice | 29 | 31741 | 31741 | 926.82 | 6.0000002510 | +0.0661667883 | 64 |
| 22lattice | 41 | 16341 | 16339 | 926.42 | 7.0000003010 | +0.0733072065 | 64 |
| 22lattice | 55 | 6941 | 6610 | 926.23 | 8.0000003510 | +0.0542293435 | 64 |
| 35band | 29 | 24731 | 24730 | 926.70 | 6.0000002510 | +0.0661667883 | 64 |
| 35band | 41 | 14811 | 14808 | 927.02 | 7.0000003010 | +0.0733072065 | 64 |
| 35band | 55 | 8861 | 8800 | 926.34 | 8.0000003510 | +0.0542293435 | 64 |
| 35lattice | 29 | 25331 | 25331 | 927.12 | 6.0000002510 | +0.0661667883 | 64 |
| 35lattice | 41 | 14111 | 14106 | 926.98 | 7.0000003010 | +0.0733072065 | 64 |
| 35lattice | 55 | 8091 | 8044 | 926.54 | 8.0000003510 | +0.0542293435 | 64 |
| mixedA | 29 | 35931 | 35927 | 926.32 | 6.0000002510 | +0.0661667883 | 64 |
| mixedA | 41 | 20961 | 20959 | 926.40 | 7.0000003010 | +0.0733072065 | 64 |
| mixedA | 55 | 11161 | 11161 | 925.70 | 8.0000003510 | +0.0542293435 | 64 |
| mixedB | 29 | 31971 | 31970 | 926.61 | 6.0000002510 | +0.0661667883 | 64 |
| mixedB | 41 | 19711 | 19707 | 926.33 | 7.0000003010 | +0.0733072065 | 64 |
| mixedB | 55 | 10971 | 10970 | 926.09 | 8.0000003510 | +0.0542293435 | 64 |
| novel | 29 | 22851 | 22844 | 927.28 | 6.0000002510 | +0.0661667883 | 64 |
| novel | 41 | 12811 | 12804 | 926.71 | 7.0000003010 | +0.0733072065 | 64 |
| novel | 55 | 7591 | 7585 | 926.28 | 8.0000003510 | +0.0542293435 | 64 |
| random | 29 | 18551 | 18551 | 926.83 | 6.1994346680 | +0.2656012053 | 0 |
| random | 41 | 10411 | 10411 | 926.99 | 7.4371102621 | +0.5104171676 | 0 |
| random | 55 | 5441 | 5441 | 927.10 | 8.6558294025 | +0.7100583950 | 0 |

</details>

