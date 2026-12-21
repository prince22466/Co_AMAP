# Exact precision lift and resource cliffs on the compact FeMoCo fit

Start with the exact [R18 fifteen-sweep R20/B31/C15 archive](../../round18/tails/README.md). Append zero least-significant bits to every one- and two-body rotation word to lift precision without changing the physical angles or the coefficient fit. Compare a bounded compiler family (J=4–12, low split 4/5/6 and prefix 0/1/2 under Q128, stock or quotient selected per bank). Independently emit and dirty-check each selected result. In every case the unchanged official molecular word kernel returns **2.235494817 Ha**; these layouts do not qualify for an official score.

| Bits | J | Exact forward T/pass | Peak ANGLE Q | Scored Q | Inner temporary Q | λeff=52 scenario | Forward T/pass cap at optimistic normalization floor |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 6 | 8 | **1041** | 128 | 381 | 253 | 103.498M | 1566 |
| 7 | 8 | 1137 | 120 | 644 | 508 | 191.417M | 135 |
| 8 | 8 | 1137 | 128 | 652 | 508 | 203.966M | −38 |
| 9 | 5 | 1604 | 125 | 633 | 508 | 238.641M | −133 |

The broader b6 plan shaves 20 T/pass with unchanged words and leaves **210 T/pass headroom** under the λeff=52 scenario, versus 190 previously. The b7 failure is not mostly an ANGLE cost increase: the official inner state-preparation workspace jumps **253→508 qubits** on the same shape. Its measured J8 circuit would require normalization ≤30.39, below the optimistic 46.786 floor. This is a fixed-shape observation, not an impossibility result for all seven-bit shapes.

## Neighboring shape envelope

Independently scan 5,458 shapes (R 10–54, B 17–48, 500–800 atom rows, C≤B and R C≥290). Count the mandatory non-ANGLE cost at the optimistic normalization floor, dropping both ANGLE cost and its additional qubits entirely. Separately count shapes that can pay for a hypothetical 1,100 T J8 pass at λeff=52 under the same compiler-family width cap; this is a scenario, not an actual compile or a lower bound of 1,100.

| Bits | Shapes impossible even with free ANGLE, at floor | Shapes permitting hypothetical 1,100 T J8 at λeff=52 | Largest J8 cap at λeff=52 |
|--:|--:|--:|--:|
| 6 | 0 | 986 | 1290 |
| 7 | 905 | 0 | 1082 |
| 8 | 4393 | 0 | 876 |
| 9 | 4933 | 0 | 673 |

The largest cap at each precision occurs at R29/B18/C10 (aggregate rank capacity exactly 290, not demonstrated chemistry). This leaves a narrow theoretical seven-bit option if it compiles below 1,082 T/pass at λeff=52 or normalizes lower. Do not blanket rule it out; for R20 the experimentally cheaper path is retaining six bits and improving geometry.

[Exact lift receipt](lift-receipt.json) · [Shape envelope](shape-envelope.json). Use the same [R16 native compilation setup](../../round16/general/README.md) with the R18 fifteen-sweep archive:

```bash
python precision_headroom.py "$R20_FIFTEEN" "$OUT"
python shape_precision_envelope.py shape-envelope.json
```
