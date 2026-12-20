# FeMoCo round 4: resource/chemistry frontier with nonzero ANGLE cost

The original S14 score is 3,355,599,588.3155375; 30× requires
**≤111,853,319.61051792**. All files here are research controls, not scores,
submissions or evidence that a compact shape can satisfy both chemistry gates.

## What survives a real lookup budget?

`envelope.py` combines the official prep/Givens cost model with the
hash-checked FeMoCo chemist PSD rank tail and the quadrature of the symmetric
and antisymmetric reshuffling tails. It enumerates R=6..96, B=11..76,
C=1..min(B,40), angles b3..8, J∈{5,9,13}, and widths at most 128.
The joint rank screen retains 150,849 shapes. The normalization is a
**sensitivity scenario** (physical floor 46.786... or 52 or 60). The
forward ANGLE Toffoli charge is nonzero and is doubled in the objective.
For each reporting combination, the exact official model is exercised;
we independently cross-checked 600 seeded model points in each scan.
The shape box does not assert anything outside the scanned range.

**At J5, ANGLE width ≤128, λ=52: maximum relaxed two-body rank** (number
of geometrically admitted shapes in parentheses).

| Bits | 1,500 T/pass | 1,750 T/pass | 2,000 T/pass |
|---|---:|---:|---:|
| 3 | 1,365 (39,327) | 1,157 (34,675) | 948 (28,694) |
| 4 | 720 (7,942) | 513 (2,246) | 341 (193) |
| 5 | 560 (3,726) | 384 (420) | none |
| 6 | 424 (678) | none | none |
| 7–8 | none | none | none |

This is a fixed-cost envelope, not a bound forcing an arbitrary circuit
to cost any particular number of Toffolis. For example, at 1,500 T/pass
and J5, b7 has a maximum relaxed rank of 513 at the physical λ floor,
but none at λ=52. b5's maximum rank is 855 at the physical λ floor,
560 at λ=52, then none at λ=60. There is substantial sensitivity to the
measured λ of a **valid** fit. At J13 the b5 maximum is only 315 at
λ=52 and 1,500 T/pass. Larger batches can cut lookup T, but consume
scored qubits.

Some cliffs are abrupt. On R18/B30/C24, b6→b7 under J5 raises inner prep
temporary qubits from **253→508** and scored total qubits from 363→623.
The official QROAM optimizer moves to a bigger block because it fits the
rotation register. Forward ANGLE budget at λ=52 goes from 1,224 to −162
(zero ANGLE T already fails **this scenario**, not all λ or J). Lowering
β changes the whole heuristic schedule, not merely the Givens charge.

A separate hard chemistry check rules out b1–2. Their Givens grid consists
only of integer multiples of π/2, so every reconstructed unit vector is
a signed basis vector, independent of the tree. Every two-body atom is
diagonal; even unconstrained signed representation on those diagonal pair
indices leaves **1.9298794759262718 Ha** from entries outside that subspace
vs the allowed 0.020 Ha. No such claim is made for b3 or higher.


## Matched compact chemistry controls

Four original FeMoCo runs used the same linked diagonal/cross initializer,
one greedy replacement sweep, a 120-step continuous fit at projected rank
440, then exact angle encoding and one group-coefficient sweep with the
integer words frozen. All E2 values are in Ha; acceptance requires ≤0.020.

| Shape (R/B/C) | Relaxed rank cap | Native greedy E2 | Continuous E2 | b5 E2 | b6 E2 | b8 E2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 18/30/24 | 432 | 2.740881 | 0.841960 | 1.781361 | 1.192034 | 0.871599 |
| 24/25/18 | 432 | 2.822235 | **0.830872** | **1.688263** | **1.158250** | **0.854705** |
| 35/15/12 | 420 | 3.607537 | 1.509612 | 2.222042 | 1.740913 | 1.523838 |
| 53/11/8 | 424 | 4.153562 | 2.070882 | 2.570890 | 2.245109 | 2.077484 |

R53 started at b6, the other three at b5. R18 and R24 have the same rank,
initial precision and protocol. R24 is better on this seed, not proof of
global shape dominance. Narrow high-headroom dictionaries did poorly
despite similar rank; increasing nominal rank alone is not a suitable
screen. The best low-bit residual (R24 b5, 1.688 Ha) is still **84×** the
gate. R18 and R24's b5 E2 were also replayed through the unchanged official
word-only evaluator; both rejected. For these diagnostics the H1 table
and identity offsets are not optimized and no circuits were scored.

**Resource reality:** On the same two-body word tables with zero placeholder
one-body words, the existing Gray-prefix compiler had these best cost
proxies across allowed batch sizes. These exact *surrogate-table* counts
are not lower bounds for another compiler or the completed word table.

| Shape / native bits | J | ANGLE width | Observed T/pass | Limit at λ=52 | Limit at physical λ floor |
| --- | ---: | ---: | ---: | ---: | ---: |
| 18/30/24 b5 | 19 | 113 | 2,176 | 924 | 1,204 |
| 24/25/18 b5 | 19 | 113 | 2,420 | 934 | 1,214 |
| 35/15/12 b5 | 19 | 113 | 2,124 | 1,153 | 1,445 |
| 53/11/8 b6 | 15 | 108 | 2,945 | 1,040 | 1,336 |

**Next bounded candidate:** R24/B25/C18 at b5 has room for
1,426 Toffolis per ANGLE forward pass at J5, λ=52, Q_total=358. Its b6
counterpart permits 1,234 T/pass. R18/b5 is the matched alternative
(1,416 T/pass with same J and normalization), not an accepted candidate.
Move the chemistry and lookup benchmarks on the same integer words
before any full circuit build. The b7 version of either is not a
reasonable λ52/J5 target under the official prep schedule.

## Reproduction

Use the pinned original FeMoCo FCIDUMP (SHA-256
`e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd`),
NumPy/SciPy and kickmix. For a fresh output directory:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python "$S16/research/floors.py" --g10 "$G10" --fcidump "$FCIDUMP" \
  --out "$OUT/floors.json" --tails "$OUT/tails.npz"
python envelope.py --g10 "$G10" --tails "$OUT/tails.npz" --lambda-eff 52 --out "$OUT/r52.json"
PYTHONPATH="$BUDGET3:$PYTHONPATH" python bits12.py --g10 "$G10" --fcidump "$FCIDUMP"
bash run_scaling.sh "$G10" "$FIT3" "$BUDGET3" "$OUT/scaling"
```

`FIT3` and `BUDGET3` refer to the round-three fit and budget scripts.
`round4_receipt.json` retains headlines and source hashes; the executable
paths reconstruct the full receipts without needing the rejected archives.

