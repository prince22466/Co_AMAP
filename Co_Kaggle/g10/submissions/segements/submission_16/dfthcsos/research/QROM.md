# DFTHC-SOS exact ANGLE loaders

These independent compilers are scoped to the FeMoCo angle words. They do
not change the chemistry factorization, numerical scorer, or acceptance
checks. For all register inputs the circuit computes
`|a,z> → |a,z XOR delta[k,a]>`; padded addresses use the zero delta.
All workspace and recorded phase are restored after each application.

## Banked algebraic-normal-form loader

`banked_anf.py` expands each binary output of the angle delta table in
the Boolean algebraic normal form. Split the input into high and low
address variables. For each bank and output, rank-factor the matrix of
mixed low-high coefficients over GF(2). Pair two cross products:

```text
(a(low) XOR v(high)) AND (b(low) XOR u(high))
  = a(low)u(high) XOR b(low)v(high) XOR a(low)b(low) XOR u(high)v(high)
```

The left side uses a single Toffoli. The last two terms on the right
depend on only one half of the address and are canceled with CNOTs
from cached monomials. Each high bank is closed under OR of its monomial
masks, making its high correction available before clearing the bank.
Low corrections are accumulated and paid from the persistent low cache.
Temporary conjunctions use HMR and the paired CZ correction; output
registers are not measured or assumed zero. Public prior art for cached
product QROM is described in the
[VQCC tools documentation](https://github.com/manwithacat/vqcc-tools/blob/main/tools/dfthc-refit/README.md).
This implementation does not reuse their source, loaders, or factorization.

With `--compress-output`, GF(2) elimination also detects dependent output
truth-table columns. CNOT conjugations on the public output register
reconstruct those columns from the independent functions. This uses
neither extra scratch nor a zero-target assumption.

`compact_qrom.py` is the fallback loader. It uses Gray-code prefix updates
and a vector XOR leaf that conjugates a single Toffoli with CNOT fanout.
This saves enough scratch for a 9-word, 12-bit batch within 128 qubits.
`check_words.py` checks the emitted family's exact angle deltas on every
valid and padded address with nonzero randomized targets, then checks
reapplication, preserved address, clean workspace, and phase.

## Reproduce

Use the repository's DFTHC verifier as an importable package, with the
official FeMoCo FCIDUMP installed (not the Git LFS pointer) and
`kickmix==1.0.0`, NumPy and SciPy available. Run from this directory:

```bash
python -m unittest -v test_compact_qrom test_banked_anf
python banked_anf.py /path/to/S14/dfthcsos/submission.npz /tmp/s16-s14-anf \
  --brot 12 --batch-size 4 --low-width 6 --bank-bits 3
python check_words.py /tmp/s16-s14-anf
python -m dfthcsos.verify /tmp/s16-s14-anf
```

For the robust C28/Huffman-11 gauge archive, the compact banked setting
uses `--brot 11 --batch-size 3 --low-width 6 --bank-bits 2 --compress-output`.
Always run the verifier on the chosen emitted family and factorization
*as a pair*. The score estimates predicted by a static circuit count do
not stand in for official local verification.

## Local verifier comparisons

| Exact local run | Score (lower is better) | T | Q |
|---|---:|---:|---:|
| Unchanged Submission 14 (1× baseline) | 3,355,599,588.32 | 93,237 | 730 |
| Gray prefix on exact S14 factorization and words | 3,136,471,172.85 | 85,739 | 742 |
| Banked ANF on exact S14 factorization and words | 2,439,891,732.29 | 72,565 | 682 |
| Banked ANF + C28/Huffman-11 (initial margin) | 2,184,154,454.41 | 66,692 | 675 |
| Banked ANF + robust C28/Huffman-11 gauge and output basis | 2,012,636,802.54 | 62,480 | 664 |

All rows above passed the unmodified local verifier with its default 64
shots/address. The last row is 1.667265× versus S14 (40.02% lower score);
its ANGLE circuits fit in 120 qubits and it also passed all 4,096 addresses
with four randomized nonzero target patterns per circuit, applied twice.
T and Q are scorer totals, not maximum ANGLE circuit
qubits. These results do not meet the 30× threshold (111,853,319.61).
The exact S14 factorization and words cannot meet it using circuit
optimization alone: even with zero-T ANGLE circuits and just one 12-bit
word in a batch, the unchanged chemistry term 49.30136925 multiplies
a fixed heuristic cost of 13,757 T and at least 646 Q, a conditional
floor of approximately 438.14 million. This does not bound a different
factorization or angle precision.
