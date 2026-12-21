# FeMoCo angle precision experiment

Scope: fixed molecular projectors in Submission 14's native factorization and
the official DFTHC-SOS accuracy gates. It does not change the official scorer.
A weighted Huffman Givens chart minimizes expected active-arm mass for a fixed
per-orbital importance proxy (squared coefficients times orbital mass).
The 11-bit words are initialized by nearest-angle rounding. Each search sweep
computes an analytic spherical pullback and chooses at most one candidate
unit-word move per row. It accepts a batch only if the **actual** molecular
two-body residual decreases, using low-rank Gram updates to test the move.
The final residual is recalculated from scratch, and the one-body eigenvectors
are regenerated from the resulting rounded two-body factorization.

(e_2) is 0.02503537 Ha at 11 bits on the original tree, 0.02453874 Ha
on the new tree before refinement, and 0.01949761 Ha after 52 accepted
sweeps. At 11 bits the final official word metrics are (e_1=0.00636278) Ha,
raw (Lambda=308.46729019), (E_{gap}=3.97682770) Ha, and
(lambda_{eff}=49.37233404). The fresh packed residual and incremental
residual agree within (1.88\times10^{-15}) entrywise. The achieved word
precision changes the geometry and does not preserve the quantized S14
Hamiltonian exactly. It stays inside the same official tolerance. This is
not itself a 30× resource result.

## Reproduce from the Co_AMAP root

Use the official verifier and Submission 14 from
`ac3a176df6bc33e37370a8de729edaad6e33ae75`. Fetch the packaged FCIDUMP
through Git LFS if it is only a pointer. The verifier checks the shipped
FCIDUMP and fixed shift by their expected hashes. The local run used
Python 3.12 and Kickmix 1.0.0, with NumPy and SciPy.

```bash
G10=Co_Kaggle/g10
VERIFIERS="$PWD/$G10/competition_material/google-verifiable-quantum-circuit-compilation"
S14="$PWD/$G10/submissions/segements/submission_14/dfthcsos"
TOOLS=/path/to/this/directory
TMP=$(mktemp -d)
export PYTHONPATH="$VERIFIERS${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1

python "$VERIFIERS/dfthcsos/verify.py" "$S14" > "$TMP/s14.json"
python "$TOOLS/compact_refine.py" "$S14/submission.npz" "$TMP/huff11.npz" \
    --tree huff_weighted --bits 11 --cycles 80 > "$TMP/huff11-chemistry.jsonl"
python "$TOOLS/../compact_qrom.py" "$TMP/huff11.npz" "$TMP/huff11" \
    --brot 11 --batch-size 10 --prefix-bits 6
python "$VERIFIERS/dfthcsos/verify.py" "$TMP/huff11" > "$TMP/huff11-verify.json"
```

The optional `angle_gauge.py` is a separate exact construction. It outputs
the same physical projectors and internal duplicate top bits, showing one
less nonredundant lookup bit per word. This alone does not reduce public word
width, state preparation, or the official score, and the J=10 experiment
above does not rely on it.
