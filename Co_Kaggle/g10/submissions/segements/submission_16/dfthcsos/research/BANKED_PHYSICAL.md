# Exact output compression on the FeMoCo angle register

The 11-bit words still occupy 11 public qubits per word. A lossless
**molecular projector sign gauge** rewrites each rotation into the principal
half-turn range and removes the positive-right-angle boundary. Changing a
node's incoming sign and negating earlier outgoing angles restores its
earlier child amplitudes. Replacing +π/2 by −π/2 then restores the selected
child amplitude. The root boundary case flips the vector's global sign,
which does not change its projector. The final table has its top two bits
equal. Across all 298,200 words in the C28/Huff11 margin candidate, the
maximum coordinate discrepancy after aligning each row's global sign was
7.77e−16; all duplicate-bit constraints held.

The banked ANF circuit computes a binary basis of the exact molecular
oracle's output columns and skips each dependent column in the expensive
AND computation. If the desired updates obey d[j] = XOR c[i,j] d[i] for
independent columns i, apply those CNOTs from the corresponding output
qubits before and after the independent XOR oracles. On arbitrary initial
word values z, the two z[i] contributions cancel, leaving exactly z[j] XOR
d[j]. This neither discards output bits nor assumes a clear incoming word.
The public selection and word registers are unchanged. The included truth
table tests check arbitrary dirty word values, legal and unused addresses,
reversibility, clean workspace, and phase.

## Reproduce

Use the pinned Submission 14 inputs and official verifier setup described
in `ANGLE_PRECISION.md`, and the repository's channel-reduction and
rotation scripts. The following produces the stable margin candidate;
`--tree s14 --keep-words` in the continuation means to keep the input
archive's now-Huffman tree and warm-start with its 11-bit words.

```bash
g++ -O3 -std=c++20 "$TOOLS/rotate_offsets.cpp" -o "$TMP/rotate_offsets"
python "$TOOLS/compact_channels.py" "$S14/submission.npz" "$TMP/c28.npz" \
    --channels 28 --brot 12 > "$TMP/c28-chemistry.json"
python "$TOOLS/rotate_offsets.py" "$TMP/c28.npz" "$TMP/c28-rotated.npz" \
    --executable "$TMP/rotate_offsets" --sweeps 12
python "$TOOLS/research/compact_refine.py" "$TMP/c28-rotated.npz" "$TMP/c28-huff11.npz" \
    --tree huff_weighted --bits 11 --cycles 100 > "$TMP/huff11-chemistry.jsonl"
python "$TOOLS/research/compact_refine.py" "$TMP/c28-huff11.npz" "$TMP/c28-huff11-margin.npz" \
    --tree s14 --bits 11 --keep-words --cycles 80 > "$TMP/margin-chemistry.jsonl"
python "$TOOLS/research/angle_gauge.py" "$TMP/c28-huff11-margin.npz" "$TMP/c28-gauge.npz" --bits 11
python "$TOOLS/banked_physical.py" "$TMP/c28-gauge.npz" "$TMP/c28-physical" \
    --brot 11 --batch-size 4 --low-width 6 --bank-bits 3
python "$VERIFIERS/dfthcsos/verify.py" "$TMP/c28-physical" > "$TMP/verify-physical.json"
```

Compiler command and processor settings are given for reproducibility; exact
floating-point iterates may depend on the target BLAS and compiler. The
circuit construction is exact for each jointly produced angle table.

The full default verifier **passed** with 19 circuits, 123 maximum circuit
qubits, 61,828 total Toffolis, 675 score qubits,
and score 2,024,628,195.562171 (**1.65739×** versus S14). The scored e1 and
e2 were 0.0061512106 and 0.0194892556 Ha.
The 30× threshold remains unmet. See [full verifier receipt](../results/physical_banked_receipt.json).
