# Exact J5 shared-prefix lookup for FeMoCo b10

All rows below use the original C28 10-bit word-pass archive after sign gauge,
unless marked. The angle table itself is not changed by the compiler.
The DFS visits a bank with a clean wire holding its shared high-address
prefix, and uncomputes that wire after finishing descendants. It trades a
few scratch qubits for avoiding repeated computation of each common prefix.

| Geometry | ANGLE forward T | Total scored T | Score qubits | Peak ANGLE qubits |
|---|---:|---:|---:|---:|
| J3/L6/prefix2 original | 24,450 | 57,380 | 661 | 117 |
| J3/L6/prefix5 DFS | 24,450 | 57,380 | 661 | 106 |
| J4/L6/prefix5 DFS | 24,054 | 56,588 | 671 | 116 |
| J5/L6/prefix5 original | 24,000 | 56,480 | 681 | 123 |
| J5/L6/prefix5 DFS | 23,310 | 55,100 | 681 | 126 |
| J5/L6/prefix5 DFS, C27 | 23,310 | 54,944 | 681 | 126 |
| J5/L6/prefix5 DFS, C28 + 8 separable planes | 23,054 | 54,588 | 681 | 126 |

The DFS saves 690 forward T versus original J5, with a larger physical
ANGLE footprint but unchanged scored qubits. The 8 separable planes save
256 more per pass. The standard exact check exhausts all 4,096 addresses
(including padding), four incoming word patterns, and both forward and
undo, for each of the 15 circuits: 491,520 applications. It checks XOR
behavior, addresses, zero workspace after return, and phase. A full
unchanged verifier remains the acceptance criterion.

The C27 and baseline C28 have identical angle words and circuits.
The coefficient rotation changes the LCU normalization, not their words.
Individual compiler geometry rows are static resource counts, not
independent molecular-verifier scores.
