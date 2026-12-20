# Round 4: compact orbital dictionaries and uniform 10-bit words

Scope: fixed FeMoCo inputs, unchanged official verifier, no upload to Kaggle.
The 30× limit for the S14 segment cost is **111,853,319.61**. The official
two-body chemistry limit is **0.020 Ha**. A word-only result checks numerical
chemistry, not the actual circuit, and is never reported as a score.

## Verified outcome

| Fully verified local arm | Cost | Ratio vs S14 | E2 (mHa) |
|---|---:|---:|---:|
| Submission 14 | 3,355,599,588.32 | 1× | 18.6396 |
| Round 3 best | 1,959,412,708.14 | 1.712554× | 19.7353 |
| C28/b10 DFS | 1,853,861,836.32 | 1.810059× | 19.7860 |
| C27/b10 DFS | 1,840,695,201.65 | 1.823007× | 19.9338 |
| **C28/b10 DFS + eight parity planes** | **1,836,570,031.19** | **1.827101×** | **19.999627** |

The best run is **6.27% lower cost** than the round-3 best, with
54,588 Toffolis, 681 scored qubits, 126 peak ANGLE qubits, and all
254,464 default shots. It is still 16.42× over the allowed cost for the
30× target. The eight-plane result is numerically tight, with just
0.000373 mHa of two-body slack. C27 is safer; the eight-plane result costs 0.224% less than C27.

[Best full replay](receipts/c28-parity8-full-replay.json) ·
[C27 full receipt](receipts/c27-b10-dfs-official.json) ·
[C28 full replay](receipts/c28-b10-dfs-replay.json) ·
[Exact compiler sweep](precision/compiler.md).

## Compact low-precision FeMoCo fits

* **Shared orbital basis.** Group spectral channel targets and find a
  single basis per group with Jacobi joint diagonalization. Then select
  and quantize only the allocated orbital rows. The paired covariance
  controls, same-count nonorthogonal cross-atom variants, and same-budget
  continuous polishing are recorded in [the atlas report](geometry/JOINT_ATLAS.md).
  The best initial R16/b8 atlas achieved 4.5370 Ha, much worse than a
  direct greedy compact start. Even after 350 matched L-BFGS iterations it
  remained worse. An intra-group diagonalization objective alone is not
  the global molecular Gram objective.
* **Transfer from a passing factorization.** At R16/B20/C20/b8, pivoted
  QR culled each source dictionary to 20 words, either from one original
  group or from it plus a partner chosen by channel alignment. Using
  residual gain to pick 16 groups beat selecting by original strength or
  randomly, but transferring from the already-good fit did not produce a
  good compact fit: 5.1651 Ha single-parent and 5.3382 Ha two-parent.
  Eight-bit decoded words and an exact official E2 replay agree on the
  latter. Both are well behind direct compact pursuit. See
  [code](transfer/transfer_dictionary.py), [single parent](transfer/single-parent.json),
  [two parent](transfer/two-parent.json), and [official word receipt](transfer/two-parent-official-e2.json).
* **Changing individual orbitals late.** From the same R16 seed, selecting
  replacements using residual directions yielded 1.225493554 Ha, versus
  1.225655670 Ha for pure coefficient refit and matched random proposals.
  The existing native integer lattice control reached 1.223670321 Ha and
  beat the new relocation. The unchanged evaluator independently reproduced
  cross and fixed results. This is negative evidence about fine local
  orbital edits on this seed, not proof against redesigned groups.
  See [code](fit/relocate_words.py) and [independent paired receipt](verification/r4-r16-cross-vs-fixed.json).

Early residual-directed relocation was more useful than late relocation:
2.516749 Ha vs 2.673781 Ha for a fixed dictionary and 2.529906 Ha for
the existing native lattice on the same initial b8 fit, with four sweeps.
On the polished seed, paired relocation followed by lattice polishing
only improved 1.223591 → 1.222386 Ha under matched twelve-sweep budget.
[Relocation comparisons](fit/RELOCATION.md).

A moderate-width scan found a different chemistry/resource tradeoff:
`R24/B25/C18` hit 0.830872 Ha continuous after a matched 120-step fit,
1.688263 Ha at b5, 1.158250 Ha at b6, and 0.854705 Ha at b8 after one
frozen-word refit. This is diagnostic only and still far from 0.020 Ha.
Shape feasibility changes sharply across QROAM scratch cliffs.

The [resource envelope](budget/envelope-lam52.json) explicitly assumes
`lambda_eff=52`, ANGLE width 128, and a stated per-forward-pass ANGLE
Toffoli budget. It uses necessary-only rank/refolding bounds, not evidence
of achievable fits. In the enumerated shape box at J=5 and 1,500 forward
ANGLE Toffolis, b5 could permit rank 560 and b6 rank 424; b7 and b8 had
no survivors under these assumptions. QROAM scratch allocation can
jump at a precision boundary, so more angle bits do not always have
a smooth cost.

## Separate higher-resource 10-bit track

The round-3 near-miss (20.0483 mHa) continued for 64 native 10-bit
moves and a bounded coefficient fit. C28 passed the exact word gates at
19.7860 mHa. The C27 coordinate PSD refit passed at 19.9338 mHa before
exact gauge changes that preserve chemistry. At C26 the same fixed words with
a 38-sweep coefficient refit missed at 20.3151 mHa. C26 is not a
candidate on the basis of that result.

Exact lookup used five angles per batch and a five-bit shared-prefix
traversal. Compute a prefix once, reuse it through its descendants,
uncompute it before returning, and preserve XOR semantics on arbitrary
incoming words. The independently checked output preserves address,
cleans workspace, and has no phase error. It uses 126 physical ANGLE
qubits (limit 128). See [generator](precision/prefix_dfs.py) and
[exhaustive word check](precision/check-words.log).

## Replay prerequisites

Use the repository's S14/round-3 recipes and the official FCIDUMP
(hydrated and SHA-256 verified); package versions unchanged. Define
`P` as the S16 `dfthcsos` folder, `V` as the official package parent,
`R4="$P/research/round4"`, and `TMP` as a new output directory.
Use the known C25/b11 sign-gauged archive from the round-3 recipe as
`C25_B11`. Use Python 3.12.16 with NumPy 2.5.5, SciPy 1.17.0, and
Kickmix 1.0.0.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
R3="$P/research/round3"
export PYTHONPATH="$P:$P/research:$R3:$R3/fit:$R3/geometry:$R3/precision:$V"
python "$R4/transfer/transfer_dictionary.py" "$C25_B11" "$TMP/single" --pool 1
python "$R4/transfer/transfer_dictionary.py" "$C25_B11" "$TMP/two" --pool 2
python "$R3/fit/check_compact_words.py" --out "$TMP/transfer-e2.json" "$TMP/two/"*.npz
python "$R4/geometry/joint_atlas.py" --selftest
python "$R4/fit/relocate_words.py" --test
```

All NPZ and KMB assets created by the experiments are local outputs,
not checked into the PR.

### Rebuild the C27 and C28 10-bit candidates

Start with the exact original S14 archive, not a resubmitted or external
factorization. The referenced predecessor R3 word checkpoint was a
numerical reject; the additional R4 refinement is necessary.

```bash
g++ -O3 -std=c++20 "$P/rotate_offsets.cpp" -o "$TMP/rotate"
python "$P/compact_channels.py" "$S14" "$TMP/c28-b12.npz" --channels 28 --brot 12
python "$P/rotate_offsets.py" "$TMP/c28-b12.npz" "$TMP/c28-rotated.npz" \
    --executable "$TMP/rotate" --sweeps 12
python "$P/research/compact_refine.py" "$TMP/c28-rotated.npz" "$TMP/huff11.npz" \
    --tree huff_weighted --bits 11 --cycles 100
python "$R3/precision/alternate_quant.py" "$TMP/huff11.npz" "$TMP/huff11-to10" \
    --source-bits 11 --bits 10 --cycles 100 --refit-steps 22 --alternations 3
python "$R3/precision/alternate_expanded.py" \
    "$TMP/huff11-to10/b10-alt-3-diagnostic.npz" "$TMP/b10-allaxes" \
    --source-bits 10 --bits 10 --cycles 100 --refit-steps 36 --alternations 2 --coefficient-first
python "$R3/precision/alternate_expanded.py" \
    "$TMP/b10-allaxes/b10-alt-2-diagnostic.npz" "$TMP/continue-b10" \
    --source-bits 10 --bits 10 --cycles 64 --refit-steps 18 --alternations 1
C28="$TMP/continue-b10/b10-alt-1-PASS.npz"
python "$R3/coord_channels.py" "$C28" --bits 10 --channels 27 --sweeps 24 --out "$TMP/coord27"
python "$P/rotate_offsets.py" "$TMP/coord27/numerical_pass-c27.npz" "$TMP/c27-rotated.npz" \
    --executable "$TMP/rotate" --sweeps 12
python "$P/research/angle_gauge.py" "$TMP/c27-rotated.npz" "$TMP/c27-gauge.npz" --bits 10
python "$R4/precision/prefix_dfs.py" "$TMP/c27-gauge.npz" "$TMP/c27-dfs" \
    --brot 10 --batch-size 5 --low-width 6 --bank-bits 5 --compress-output
python "$P/check_words.py" "$TMP/c27-dfs"
python -m dfthcsos.verify "$TMP/c27-dfs"

# Same coefficient refit and toolchain are not needed for C28:
python "$P/research/angle_gauge.py" "$C28" "$TMP/c28-gauge.npz" --bits 10
python "$R4/precision/prefix_dfs.py" "$TMP/c28-gauge.npz" "$TMP/c28-dfs" \
    --brot 10 --batch-size 5 --low-width 6 --bank-bits 5 --compress-output
python -m dfthcsos.verify "$TMP/c28-dfs"
```

Floating-point tie breaks can change regenerated archive digests. Only call
the rebuilt run a pass if it passes the official verifier on its own files.
The archives in the published receipts are pinned by digest.

For C28 with the eight compiler-aware planes, use the same `C28` word-pass
checkpoint (no extra sign gauge after the parity search, which checks its
own output gauge and exact binary function):

```bash
python "$R3/precision/separable_batches.py" "$C28" "$TMP/b10-j5-parity" \
    --bits 10 --batch 5 --low-address-bits 6 --attempts 18 --max-pairs 10 --polish 8
python "$R4/precision/prefix_dfs.py" "$TMP/b10-j5-parity/parity-8-PASS.npz" "$TMP/c28-parity8" \
    --brot 10 --batch-size 5 --low-width 6 --bank-bits 5 --compress-output
python "$P/check_words.py" "$TMP/c28-parity8"
python -m dfthcsos.verify "$TMP/c28-parity8"
```

The parity-8 word chemistry margin is only 0.000373 mHa below the two-body
cap, versus 0.066243 mHa for C27 and 0.213959 mHa for the original C28.
Do not treat such margins as transferable across floating-point rebuilds.

### Next handoff

Prioritize moderate-width R24/B25/C18-like dictionaries and physical
residual-driven relocation early in a fit, with matched controls and a
precision/resource budget before compiling. Preserve the robust C27
backup. The [partial-bank experiment](precision/partial_bank.py) is a
word-only result that recovered chemistry slack (19.91955 mHa) while retaining all eight
full planes; it is not a new fully verified score.
