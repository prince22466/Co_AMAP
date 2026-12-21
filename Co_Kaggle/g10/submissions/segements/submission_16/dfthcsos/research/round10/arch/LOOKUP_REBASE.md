# Exact mixed-address rebase on fixed FeMoCo words

R27/B23/C16, five-bit Round 9 adapted low-three-bit table, SHA-256
`8be5b94697c1609c6f6bce8aa6aee3954a85f0df9c87f0997adac1776ad5caff`.
No tensor coefficients, orbitals, shifts, chart, angle words, or official
verifier changed. This is a fixed-chemistry diagnostic, not a submission.
Official word E2 is unchanged at **6.117421 Ha** versus the 0.020 Ha gate.

## Exact algorithm

For an address split (low bits, high bits), take the ANF of each output
truth function including its zero-padded tail. Its *mixed signature* is
the binary vector of coefficients on monomials with nonconstant factors
in both partitions. The remaining pure-low/pure-high terms cost no mixed
Toffoli once their caches are available. For any dependent mixed output,
XOR into it the selected independent outputs that span its mixed
signature. It now has only pure terms, which we **keep**, and does not
require mixed multiplications. This is different from dropping only
dependent *full truth functions*, because two functions with different
pure terms may share a mixed signature. On the structured input the
principal duplication is the padded final window boundary.

This rebases output registers by an invertible linear map A implemented
via CNOT. In use the circuit maps arbitrary dirty incoming output
y → Ay → Ay ⊕ Af(address) → y ⊕ f(address), restoring the original
public register basis. The true-input table is never rebased on disk.
We used an ordinary output-basis simplification inside the unchanged
DFS emitter after the mixed-signature rebase. Purely linear
conjugation leaves peak width and Toffoli-like count unchanged given
the post-rebase table, but adds an explicitly counted CNOT overhead.

Sweep all legal J values with valid DFS layouts (1–21 here), all low
splits 1–6, all legal prefix depths, and compare the stock DFS, DFS with
the mixed-output change, and choosing per-batch variants under a single
peak width cap. Report the lowest total-resource proxy at each J with
the assumed λ=52. The final best per-batch variant picked the same
split throughout: L=6, prefix=0, J=9. This is not a global circuit bound.

## Result

| Layout | Forward lookup T | Peak ANGLE Q | Scored Q | λ=52 cost proxy | λ=52 T/pass headroom |
|---|---:|---:|---:|---:|---:|
| Round 9 stock J7 | 1,245 | 115 | 368 | 107.889M | 103 |
| Stock J9 | 1,128 | 125 | 378 | 106.221M | 143 |
| Mixed quotient at J7 | 1,220 | 115 | 368 | 106.932M | 128 |
| **Mixed quotient at J9** | **1,106** | **125** | **378** | **105.356M** | **165** |

The best reduces the λ=52 proxy by **2.35%** versus the Round 9
geometry despite its wider word register. At fixed J9, rebasing removes
22 forward T for 294 additional CNOTs across the family. Peak ANGLE
qubits remain well within the physical 128 cap. The 165 T is extra
*forward* capacity relative to the 30× threshold under assumed λ=52,
not available chemistry improvement or any physical λ estimate on this
rejected diagnostic. The 30× segment score remains unmet.

The exact emitter matches all modeled best batch counts, then all nine
emitted circuits pass 4,096 randomized dirty-word cases (all 1,024
addresses repeated four times, including pads) in forward and undo
directions, for 73,728 simulator applications. Public selection, scratch
and phase are checked. See the [receipt](rebase-receipt.json) and
[run log](rebase-sweep.log). This is not a full official shot replay.

## Reproduce

Build the pinned Round 9 adapted low3 archive by using `--archive`
in the command from [EARLY_XOR_TEMPLATES](../../round9/template/EARLY_XOR_TEMPLATES.md).
Use the same original organizer verifier, pinned FCIDUMP, and Round 9
PYTHONPATH; its Round 5 budget and Round 4 precision utilities are
required. From the Submission 16 dfthcsos directory `P`, with a new
scratch directory `OUT` and generated `ADAPTED`:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$P/research/round10/arch/rebase_lookup.py" "$ADAPTED" "$OUT"
```

The generated `receipt.json` contains per-batch plans for every J; the
tracked copy summarizes each non-winning layout. No generated circuit
or diagnostic NPZ binary is tracked here.
