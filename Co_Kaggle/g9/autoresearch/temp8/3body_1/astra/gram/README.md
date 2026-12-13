# Complex Gram rank continuation: no real score promotion

**Representation.** In dimension one, square i has center pᵢ∈ℂ, direction uᵢ of norm 1 and signed axes ±uᵢ, ±iuᵢ. With the fixed frame e=1, G is the Hermitian Gram matrix of e, all pᵢ and all uᵢ. G⪰0, rank(G)=1, and Gᵤᵢᵤᵢ=1. Choosing a signed face direction v from i or j gives the exact separation constraint
Re⟨v,pⱼ−pᵢ⟩ ≥ (1+|Re⟨uᵢ,uⱼ⟩|+|Im⟨uᵢ,uⱼ⟩|)/2.
For a fixed signed face this means four linear inequalities in G (all signs of both absolute values). The four projections of pᵢ±uᵢ/2±iuᵢ/2 onto e and ie give linear box constraints. The radial bound ‖pᵢ‖²≤L²/2 is valid for a centered genuine L×L box. At rank one, the rank factor fixes the only global phase by taking e=1.

**Experiment.** The higher-rank factor solve is numerical, not a global SDP solver. Maximum signed face is selected for each pair at a given iterate. L-BFGS optimizes factors in ℂ³ under normalized uᵢ. Successive hidden-component penalties .01,.04,.16,.64,2.56 steer material into the actual box frame; then project each center into the first complex coordinate and normalize its first direction to modulus one. Optimize and perform a true fixed-face LP at rank one, identical to the end of the matched direct rank-one arm. Same cold physical start, 12 seeds and iteration caps for both arms. Different actual evaluations and per-step costs; not equal time. Nonleading spectrum tracked on the stack [e; p/(L/2); u].

**Why an SDP proxy does not count.** For n=2, L=1.5 choose e=(1,0), centers (0,±.55), directions (0,1). They pass all relaxed inequalities while square area 2 also fits nominal 2.25. But in the physical plane each center component has range at most .5, so squared center distance ≤.5 <1, impossible for the two inscribed unit-diameter disks. Control also compares rank-one margins against explicit polygon corner projections on 21 pairs; directional gradient error on an independent higher-rank fixture <2e−7.

| count | direct rank 1 | rank 3→1 | exact baseline |
|---|---:|---:|---:|
| 11, gate 3.98 | 2/12, 3.976562733 | 1/12, 3.975795631 | 3.877083590 |
| 18, gate 4.98 | 4/12, 4.965334462 | 2/12, 4.971136928 | 4.822875656 |

All 48 restored-layout files pass all three v20 parser routes. Lift used nonprincipal mass (.29–2.32% at initial stage across both counts), shrank it below .000012% at final penalty, but hit fewer calibrated physical gates on both counts while using 6636 vs 4662 and 6937 vs 4858 objective calls. Marginally better best n11 does not justify expanding; no production target or submission, no change to S13.

Replay from this folder, one BLAS thread: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=../../../local_replay python replay.py ../../../s13.csv
To regenerate (no S13 inputs) in a fresh directory, copy experiment.py and physical.py and run experiment.py 11 3.98 then experiment.py 18 4.98 under one BLAS thread.
