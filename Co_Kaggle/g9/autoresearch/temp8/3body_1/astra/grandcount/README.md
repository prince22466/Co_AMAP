# Exact rod calibration recovered the density of states, but missed the mixing gate

The proposed square method was **not run**. Flat-histogram sampling covered all six rod counts and mixed more quickly than a well-chosen fixed chemical potential, but not twice as quickly as required. Zero n26 square optimizer calls; no competition candidate, no score change.

| Identical-budget frozen arm | Complete 2→7→2 trips, four seeds | Total |
|---|---|---:|
| Full frozen count weights | 202, 219, 223, 239 | 883 |
| Fixed fugacity, endpoint-balanced from the same training | 164, 154, 153, 161 | 632 |
| Greedy, no deaths | 0, 0, 0, 0 | 0 |

**Ratio 883/632 = 1.39715**, below the preregistered 2× threshold. The greedy control reached seven rods once per seed, illustrating why visitation alone was not a pass. Maximum error of the five pooled adjacent log-volume estimates was **0.03856**, comfortably within 0.16. This is a result on one-dimensional unit rods, not two-dimensional squares.

## Model and checks

The proposal operates in a fixed physical box. At count n it can make a rigid symmetric translation/rotation, or insert/delete a *real full-size* particle. No accepted step can introduce overlap or cross a wall. For a birth, draw K=8 uniform poses; if B pass the hard geometry test, select one uniformly among those B. The Metropolis factor is exp(w[n+1]−w[n]) A B/[K(n+1)], where A is the pose position domain measure (orientation, where relevant, is normalized). For a death, select one of n particles uniformly; consider its own pose plus K−1 fresh trials against the remaining set to get B, and use the reciprocal factor. Within a frozen arm K does not depend on configuration. Impossible proposals self-loop. The weight estimator adapts only during a separate training chain; production weights are fixed. Fixed fugacity uses the secant between frozen endpoint weights. Greedy has no accepted deaths.

The independent balance oracle explicitly enumerates every possible K=3 forward and reverse trial tuple on nine hard-rod sites for all 89 valid subsets, 235 distinct one-particle insertion edges; all rational detailed-balance flux errors are zero. Continuous rod ground truth on length L with indistinguishable unit rods is V_n=(L−n)^n/n!: order their center coordinates and subtract cumulative hard lengths. Frozen occupancy h_n is proportional to e^(w_n) V_n, so differences of log(h_n)−w_n estimate adjacent log-volume ratios. The visit histogram counts Markov steps, not compute time.

One training chain cost 2.8 million placement queries, charged equally to each arm; each of four production seeds cost 950,000 queries per arm. Physical placement calls are counted even when rejected by a wall. Pair-test counts differ because cheap early rejection and the number of particles differ, and are included in the receipt. Every two-dimensional target pose was kept out of calibration. The scalar-only n26 reference before freezing was 5.6213203435596468; the 5.81 diagnostic target was **never attempted**. All computations were local on CPU.

An initial readout clipped the final batch to fill the final query slots, giving 885 vs 632 trips (1.4003×). To keep the K-trial balance proof exact for every *changing* state, the final replay spends any unused final slots below K only on validation of an unchanged legal pose. No gates, seeds, or budgets were changed. The sealed result above uses that stricter rule; both failed and neither triggered any n26 work.

## Replay

From the G9 scratch directory:

```sh
sh research_astra_solver/grandcount/run.sh research_astra_solver/grandcount/replay
cmp research_astra_solver/grandcount/rod.json research_astra_solver/grandcount/replay/rod.json
```

Files: `freeze.json` (gates), `mc.cpp` (hard-body sampler), `gate.py` (independent discrete oracle, continuous oracle, fixed controls, reporting), `run.sh`, `rod.json` (sealed primary receipt), `README.md`. The output directory also contains per-seed raw counts, adaptations and rod witnesses. No square output was generated.
