# Joint multi-eigenmatrix orbital dictionaries

This is a fixed FeMoCo R20/B31/C15 geometry experiment, not a submission or an optimization of the verifier. It builds all two-body rows afresh; the Round 21 anchor supplies **unchanged first 76 one-body angle words only**. All reported chemistry uses the fixed organizer source. Both the continuous dictionaries and their native six-bit decodings get the same three cyclic rank-15 PSD fit sweeps. The unchanged molecular word kernel independently checks E2, which does not include the one-body gate, normalization, gap or verification shots.

## Construction and matched controls

1. Unpack the leading 300 target Gram eigenvectors as signed symmetric orbital matrices; weight each target channel by its eigenvalue for local least-squares matching. The unrestricted rank-300 optimistic tail is **0.0166971 Ha**. It is not a realizable orbital shape.
2. Balance these target matrices among 20 groups of 15 using the established R18 normalized square-density affinity. The unchanged R18 shared polarization frame provides a same-size baseline, with the same mode assignment as the primary treatment.
3. Independently inside each group, select a 31-row shared dictionary. At every step propose rank-one projectors from the two largest-absolute eigenvectors of high-residual target matrices and from leading joint residual mixtures. Score by the exact multi-channel reduction after orthogonal projection away from already-selected packed features; do not score density alone.
4. Refine the orbitals via variable projection with shared linear coefficients proportional to the projected residual. Re-solve the ridge-regularized linear coefficients before each tangent-gradient step; accept only monotonic decrease of the local objective. Its improvement need not lower the full molecular E2.
5. The sparse treatments truncate each *offered* eigenvector to its largest physical components before the shared projection score. A separate reassignment arm performs a capacity-exact Hungarian step, giving each group 15 target modes based on packed projection energy under its learned dictionary, then rebuilding and refining those dictionaries.

## Measured outcomes

| Geometry | Continuous E2, Ha | Exact b6 word-kernel E2, Ha | Uncoupled span floor, Ha | Fitted rank b6 | Best layout J / forward T/pass |
|---|---:|---:|---:|---:|---:|
| R18 density/polarization, matched | 5.722288 | 5.765007 | 1.386596 | 297 | 7 / 3,005 |
| Joint residual pursuit | 4.158917 | 4.245422 | 0.974453 | 298 | 7 / 3,032 |
| Pursuit + variable projection | **4.065348** | **4.145720** | 0.906779 | 296 | 7 / 3,038 |
| Pursuit, support cap four | 4.284826 | 4.299285 | 1.005182 | 291 | 8 / 1,876 |
| Pursuit, support cap six | 4.307540 | 4.333405 | 1.107461 | 294 | 7 / 2,219 |
| Pursuit, support cap eight | 4.253155 | 4.327802 | 1.086592 | 298 | 7 / 2,364 |
| One capacity-exact realignment + refinement | 4.074039 | 4.173588 | **0.873536** | 291 | 7 / 3,040 |

- Joint variable projection is **28.1% lower E2** than the same density assignment and fit schedule. The roughly 0.08 Ha difference between its continuous and b6 results is not the reason it misses the 0.020 Ha gate. Its robust 24-sweep group-aware rejection witness is **2.379051 Ha**, much stronger than the uncoupled 0.906779 Ha floor. Group constraints and orbital geometry both matter.
- Projection-based realignment moves 195 of 300 channels relative to the original group labels and improves the span lower bound, but not the observed grouped fit. Do not rank designs by span floor alone.
- The four-support version preserves most of the chemistry gain and lowers the best modeled lookup to 1,876 T/pass at peak ANGLE Q128. That remains over its optimistic floor-normalization cap of 1,566 T/pass. Exact support screening separately excludes a homogeneous four-component R20/B31 geometry as a final pass. Higher-support probes raise the measured bill without improving the grouped E2 substantially.
- No tested new geometry reaches or beats Round 21's much smaller compact chemistry error. The dense VP geometry does raise the actual fitted rank to 296 vs Round 21's 249, yet it fits the target much worse. Higher assembled rank is not the optimization target by itself. A future useful application may use the *directions* from a joint dictionary to propose lookup-native coupled rows across several existing groups rather than emitting the dense dictionary wholesale.

The resource columns use exact static bills for the tested dispatches, not a universal gate lower bound. No circuit emission or full verifier replay was warranted for these over-budget and chemistry-rejected arms.

## Reproduce

Use the pinned S14 archive, the Round 21 completed wide geometry archive, and the same numeric environment as Round 21. Put the Round 18 lowrank and Round 19 witness directories on the import path in addition to the earlier six-bit compiler, quantized-pursuit helper, and organizer verifier. The input and result digests are recorded in the JSON files.

```bash
python -m unittest -v test_joint_orbitals
python joint_orbitals.py S14.npz R21-wide-completed.npz dense
python joint_orbitals.py S14.npz R21-wide-completed.npz sparse --modes sparse4 sparse6 sparse8
python joint_orbitals.py S14.npz R21-wide-completed.npz realigned --modes realign
python group_witness.py S14.npz dense/vp.npz vp-witness24.json --sweeps 24
```
