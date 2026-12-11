# Rotational collision handoffs: movement propagated, but cold packing did not improve

**No score offer or n264 search.** The active unit square follows a circular orbit about a freely chosen pivot, changing its center and bearing together. On first contact the square stops just short and the struck tile can take up the same signed rotation about that pivot. At the shared contact point the two rigid velocity fields agree, so switching which tile moves reverses their relative closing velocity. This is a geometric optimization heuristic inspired by [event-chain algorithms](https://arxiv.org/abs/0903.2954), not a detailed-balance or physical-simulation claim. Related polyhedral work treats [translational chains and rotation trials](https://arxiv.org/abs/2104.06829). No outside packings or trained data were used.

| n11 from 24 identical independent legal loose grids | Restart active square | Lift activity to collision partner |
|---|---:|---:|
| Unrepaired three-route width, best | **4.027716596** | 4.062218469 |
| Median width | **4.093295230** | 4.106396389 |
| Legal endpoints; sides ≤3.92 | 24/24; 0 | 24/24; 0 |
| First-collision queries | 786,432 | 786,432 |
| Enclosed positive arcs taken | 608,821 | 718,641 |
| Handoffs; successive handoffs >0.001 rad | 0; 0 | 331,137; 43,569 |
| Unresolved arc proposals rejected | 12,149 | 13,260 |

Lifting won only 7/24 paired seeds. It produced substantially more real motion but failed the preregistered cold gate and did not beat S13 n11 = 3.8770835900. Each result here is the tight box actually occupied by **all eleven full-size squares**, with no LP, geometric repair, or packing borrowed from another count. This is a bounded negative result, not a proof about all event-chain strategies. Do not start a production search from this gate.

## How events and paths were checked

1. For a rotating vertex and a fixed face, the inward crossing solves A cos(t)+B sin(t)=C. Retain the earliest descending root lying on the finite face segment. Test all active vertices against all fixed-tile face normals **and vice versa** (reverse rotation in the moving frame); check wall crossings too. Bound the total center/corner displacement over the requested arc to skip distant pairs safely. A predicted collision stops the active body short by up to 1.8×10⁻⁷ units of tip travel. Chains transfer activity at the predicted would-be contact, not after intersecting.
2. **Independently guard the swept path, not only its endpoint.** Each corner orbit is contained in the convex hull of its endpoint positions enlarged by R·(Δθ)²/8 (chord interpolation error), with R an upper bound on the distance from pivot to any corner. Axis support of the two rigid endpoint squares plus this margin and a 10⁻¹² guard bounds the whole interval's projection. Require a separating axis for each possible obstacle over the entire interval, and wall containment. Subdivide unresolved intervals to depth 17, then veto an unresolved proposal. The geometry is an analytical enclosure evaluated in double precision with guards; it is not a formally directed-rounded interval proof. The independent all-square validator checks saved endpoints as well.
3. Every fourth proposal, re-center the coordinates and try a common scaling of **centers only**, preserving true tile size and bearing. The four SAT normals are unchanged throughout; for each pair its best axis remains separating along the entire linear contraction, bounded by the chosen common factor and a positive clearance. Tighten/relax the empty outer wall margin identically in both arms. Chain length ≤4; the matched restart arm always draws the ordinarily scheduled active tile. Both consume the same random draws and exactly 32,768 analytic collision queries per seed; guard workload may differ.
4. **Planted non-grid control:** three oblique tiles place two different collision partners at prescribed 0.12 and 0.10 radians of motion; activity then rotates the third 0.081 rad. Three proposals re-activating the original tile leave the third unmoved. All three guided arcs passed the enclosure plus 101 independent SAT checks per arc. A separate dense SAT bracketing test of 117 random two-/three-square configurations found 73 entries and 44 no-hit cases; all agreed with the analytical first-event routine at that sampling resolution. The sampled test alone is not the path guard. In the actual cold calibration the independent control draws fresh random active tiles, not always the first tile.

## Replay

```sh
d=research_astra_solver/lifting
sh "$d/run.sh" s13.csv "$d/replay" local_replay
```

Source: `lift.cpp` (analytic event, enclosure and optimizer), `lab.py` (independent physical SAT/swept fixtures), `coldrun.py`, `check.py`, `run.sh`, `freeze.json`. Evidence: `fixture.json`, `arm_0.json`, `arm_1.json`, `best_0.csv`, `best_1.csv`, `checks.json`. Build the shared library locally. Numeric summaries/final hashes replay deterministically in the pinned environment; per-trial wall-clock seconds are not byte-reproducible. No remote writes or upload.
