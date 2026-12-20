# Round 5 lookup / FeMoCo b10 ninth-plane diagnostic

The source is the exact Round 4 partial-bank FeMoCo word-only archive,
SHA-256 `4f6471e9a7fb3f47b1e7f44f7128e24ab9d38e0db18c6d7e9232cf1ff32ad815`,
not the eight-plane archive from which it was fitted. Independently
rerunning the unchanged official word evaluator returned E1 =
15.675558365 mHa, E2 = 19.919549907 mHa and λ_eff = 49.405473274.
The exact bank structure predicts 23,042 forward Toffolis.

## Why this differs from the earlier nine-plane near misses

The partial-bank refinement left more two-body chemistry margin while
retaining all eight fully separable planes. We leave the columns of
those eight planes untouched. To add one more, select j and i=j−5 in two
successive five-word batches and force their low-bit XOR to depend only
on the six high address bits. For each physical row, rank the four
candidate moves (one native +1 or −1 angle tick, in one of the two
columns) using one-body or two-body gradient/curvature and choose only
moves inside the existing lossless top-bit gauge. Use only a zero label
for the last, partial address block so official padding remains zero.
This also avoids regenerating unrelated one-body words: the partial
banks can depend on those leading 76 addresses.

The surrogate ranks proposals; it never scores a submission. Independently
rebuild the true E2 update including rows sharing a DFTHC group and then
evaluate both E1/E2 and the other numerical gates with the official word
kernel. Assert all previous full planes and every partial constraint
whose columns are untouched. For the specific compiled J5/L6/prefix5
layout each mixed bank has at most two high monomials, hence binary
matrix rank at most two. The exact decomposition therefore uses one
Toffoli for every nonzero mixed bank, plus a fixed 114 per slot (57 low
monomial nodes, 26 high prefix nodes, 31 one-bit extensions). Score in
the log is resource projection, not full verifier acceptance.

## Reproduction

Set `P` to Submission 16's dfthcsos directory, `V` to the parent of the
unchanged official dfthcsos verifier, `R4` and `R5` to the research round
directories, and use the exact partial-bank archive produced by the
Round 4 recipe. The path for the last argument must not already exist.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$P:$P/research:$R4/precision:$V"
python "$R5/look/ninth_plane.py" "$PARTIAL_BANK_ARCHIVE" \
    "$R4/precision/parity-word-receipts.json" \
    "$R4/precision/partial-bank.log" "$OUTPUT" --trials 18
```

All metrics are for this molecule and fixed chart only. FeMoCo word-gated
diagnostics and their static resources are not evidence of passing a
full circuit replay or of reaching 30×.
