# Warm group merge replay

From the repository root, set `S14` to the directory containing the pinned
Submission 14 files, `P16` to this PR's `submission_16/dfthcsos`, and
`TMP` to a new scratch directory. Follow the main README's official
verifier setup and set NumPy/BLAS threads to one or two. The produced
setup and circuit artifacts are deliberately not committed.

```bash
W=$P16/research/round2/warm
python "$W/make_target.py" "$S14/submission.npz" "$TMP/packed.npz"
python "$W/merge_probe.py" --source "$S14/submission.npz" --dir "$TMP/seed" \
  --basis 60 --channels 55 --pair 55 64 --pairs 1 --steps 75 \
  --packcache "$TMP/packed.npz"
python "$W/deepen.py" --source "$S14/submission.npz" \
  --warm "$TMP/seed/merge-55-64.npz" --setup "$TMP/packed.npz" \
  --steps 350 --bits 12 --out "$TMP/merged"
python "$P16/banked_anf.py" "$TMP/merged/submission.npz" "$TMP/compiled" \
  --brot 12 --batch-size 4 --low-width 6 --bank-bits 3
python -m dfthcsos.verify "$TMP/compiled"
python "$P16/compact_channels.py" "$TMP/merged/submission.npz" "$TMP/c30.npz" \
  --channels 30 --brot 12
python -m dfthcsos.verify "$TMP/c30.npz" "$TMP/compiled" --tree-edges "$TMP/c30.npz"
```

Indices are zero-based. The first merge changes two R groups to one. Local
optimization uses the actual global shifted pair Gram. It regenerates the
dependent one-body eigenvectors and checks the same numerical gates before
emitting a submission-compatible artifact. It is not guaranteed to be
bit-for-bit identical across BLAS or optimizer versions. Neither verified
R64 arm beats the earlier 11-bit best.
