# Fresh sparse polarization atlases

This compact initialization starts with **no retained two-body groups**. The official FeMoCo target, symmetry shift, Givens chart, bit depth, and fixed one-body lookup rows are unchanged. Every group uses the same R27/B23/C12/b6 dimensions as the compact comparator.

For every covered physical orbital pair (i,j), the dictionary contains the two basis orbitals and the ray (e_i+e_j)/sqrt(2). Its packed uuᵀ features span exactly the two diagonal directions and the off-diagonal direction: subtract half of each diagonal projector from the mixed projector. For overlapping pairs the diagonal projectors are shared. Each added pair therefore costs one new ray plus its as-yet uncovered vertices. All of these directions are representable exactly by the original six-bit chart. The synthetic branching-tree oracle checks direct feature reconstruction after integer encoding.

Each group grows 23 such coordinate slots under a Frobenius-marginal criterion. An added package is ranked by its contributions within the selected coordinates (including off-diagonal interactions), divided by the number of actually new coordinates. We choose between six shortlists by exact residual PSD fit, rank capped at twelve. The same full residual and rank projection are used in each sweep. We compare stars, where all edges touch one center, with general support graphs (forest in the CLI; cycles are allowed). In each arm there is one construction pass and two cyclic replacement/refit passes.

| Geometry | Exact decoded E2 | Frozen dictionary signed union floor | Union dimension | J8/Q128 best T/pass |
|---|---:|---:|---:|---:|
| Canonical stars | 4.259981600 Ha | 1.473170129 Ha | 307 | 1,190 |
| Canonical general graph | **3.561329178 Ha** | **1.442059331 Ha** | 226 | **1,179** |
| R14 geodesic comparator (not matched; prior compact warm start) | 2.882917010 Ha | not recomputed | not recomputed | 1,171 |

At hypothetical λ=52, the two fresh arms are inside the ANGLE envelope: 109.976M and 109.541M proxy cost at J8/Q128 respectively. Each emitted lookup passed 81,920 dirty word/padding/undo applications. The checks concern real decoded words, not placeholder gate counts. The molecular word-kernel agrees with packed E2, but **neither geometry approaches the 0.020 Ha E2 gate** and there is no claimed complete score. The general graph improved matched final E2 by 16.40% while using fewer packed directions, but 226 directions is itself below the necessary rank 290 for this fixed molecular target. Reweighting the frozen dictionary alone cannot pass. Consider a diversity/union guard before using the graph as an initializer for a full continuous orbital refit.

## Reproduce

Set S14 to the unchanged official local baseline archive, B6 to the R13 completion-first winner, and ensure the pinned official FCIDUMP is hydrated. Use the same imports and dependencies as the R13 sixth-bit lane (Round 3 fit, Round 5 budget, Round 9 templates, Round 10 arch, Round 12 rank and other imports of unlock_sixth; add this folder). Pin OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1. Receipt hashes pin both inputs and generated archives. In a fresh output directory:

```sh
python polar_atlas.py --selftest
for arm in star forest; do
  python polar_atlas.py --source "$S14" --incumbent "$B6" --out "$OUT" --arm "$arm"
  python check_atlas.py "$OUT/$arm.npz" "$OUT/$arm.json" "$OUT/$arm-exact"
done
```

## Fresh global rotated atlas

The separate rotated arm picks nonoverlapping physical orbital pairs from the top 32 modes of the original shifted packed target. Each pair is rotated by the snapped b6 Jacobi angle that best improves aggregate weighted diagonal capture across those modes. With this fixed common basis, run the same graph method in the corresponding packed coordinates, then encode to actual original-chart b6 words and run five PSD coefficient sweeps from zero. The [matched refit](matched-refit.json) reruns the canonical graph under the same five-sweep, zero-start procedure (and independently reproduces the 29-rotation result). This operation differs from changing the published one-body input: the original one-body words are byte-identical across all arms.

| Geometry | E2 after five matched zero-start refits | J8/Q128 T/pass | λ=52 cost proxy | Distinct pair-coordinate slots |
|---|---:|---:|---:|---:|
| Canonical general graph | 3.128726705 Ha | 1,179 | 109.541M | 226 |
| Four shared orbital rotations | 3.124174183 Ha | 1,323 | 115.246M | 227 |
| Twenty-nine shared orbital rotations | **3.065087708 Ha** | 1,556 | 124.479M | 245 |

The four-rotation limit reduces matched E2 by 0.146% at a cost of 144 T/pass, and the 29-rotation arm by 2.03% at a cost of 377 T/pass. Both lose the λ=52 resource envelope and neither reaches 0.020 Ha. The 29-rotation word assignment exceeds this compiler layout's J8 scenario cap even at the physical λ floor (1,551 T/pass); the experiment does not bound alternative compilers. Both emitted rotated lookups passed 81,920 dirty word/padding/undo applications. The tested R13 inactive-high-bit completion helper requires pair-locked high bits and rejected the native unpaired words at that precondition; no resource gain or chemistry change from completion is claimed. Because reconstruction, rotation, and quantization are all deterministic per slot, the reported union count also caps the actual number of unique packed rays for each fixed geometry.

```sh
python rotate_atlas.py --source "$S14" --incumbent "$B6" --out "$OUT"
python rotate_atlas.py --source "$S14" --incumbent "$B6" --out "$OUT4" --turn-limit 4
python check_atlas.py "$OUT/rotated.npz" "$OUT/rotated.json" "$OUT/rotated-exact"
python check_atlas.py "$OUT4/rotated.npz" "$OUT4/rotated.json" "$OUT4/rotated-exact"
python matched_refit.py "$S14" "$OUT/matched-refit.json" "$OUT/forest.npz" "$OUT/rotated.npz"
```

Receipts: [canonical star](star.json), [canonical graph](forest.json), [four turns](four-turn.json), [all positive disjoint turns](rotated.json).
