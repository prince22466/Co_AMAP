# Round 9: early shared-window XOR constraints

Fixed FeMoCo76o113e R27/B23/C16, five-bit diagnostic. The chemistry test
uses the unchanged official E2 decoder with fixed shifts. The circuits
are actual lookup-only emissions, not full submissions. Every arm
fails the 0.020 Ha E2 gate.

## What changed

For each of the seven Givens batch lanes and each locked bitplane,
learn a rank-K GF(2) subspace of **shared 64-address low patterns** from
the same one-body/two-body seed table. A live window may pick any XOR
of the K templates, or its complement, rather than one medoid. Greedy
template selection minimizes observed Hamming distortion; ties are
deterministic. Each window assignment is made once from the source
and then fixed during pursuit. K0 is a constant/complement per window.
For full windows this leaves the mixed split rank of a locked bit
at most K; clipping the last window to true zero padding contributes
at most one extra low pattern. Exact circuit counts can still differ
because output dependencies and padding change.

The two highest bits retain the admissible gauge tie. At every two-body
proposal choose the nearest circular word satisfying the assigned bit
constraints; **all unlocked bits can adapt**. This differs from
bluntly replacing independent bits of a completed fit. Run two greedy
and two native sweeps with seed 839 for each arm, accepting weights via
exact local rank-capped PSD refits. Keep the same grouping and shifts
in every arm. Recompute the one-body diagnostic table and project it
into the same shared family before measuring lookup cost. The all-bit
arm fixes the entire word table, so its early sweeps optimize weights
only. A companion late-projection control starts from the same
higher-quality archive and performs two cyclic PSD sweeps without
moving projected orbitals.

## Measured result

| Arm | Official word E2 (Ha) | Exact emitted forward DFS T | Peak ANGLE Q |
|---|---:|---:|---:|
| Unconstrained control | 2.518474 | 2,595 | 115 |
| Low two planes, K0 | 4.907258 | 1,700 | 115 |
| Low three planes, K0 | **6.897838** | **1,245** | 115 |
| Low three planes, K2 XOR | 7.792228 | 1,558 | 115 |
| All planes, K2 XOR | 10.648617 | **1,216** | 115 |

At scenario lambda 52 the cap is 1,348 forward T, so two arms are
under the resource-only budget. The low-three K0 arm has a 107.889M
scenario cost against the 111.853M cap; its exact E2 is still 345×
the allowed threshold. The all-plane arm has a 106.779M scenario cost.
These lambda proxies are **not** normalizations of the rejected
diagnostics and are **not** a 30× competitive result. Both arms passed
simulated exact dirty-XOR semantics on all 11 circuits × 4,096 inputs
× 2 applications, including padded addresses and clean uncomputation.

Adding XOR expressivity does not guarantee better chemistry: the
basis and window labels are selected by Hamming distortion of the
source, not by optimizing the molecular Gram objective. At low three
bits K2 worsens both measured metrics compared to K0. We should not
spend longer refitting fixed labels solely because the lookup proxy
crosses the budget. The direct next variable to try is choosing the
offsets in the molecular objective while the basis is constrained,
rather than adding another Hamming template.

## Reproduce

Use the unchanged official verifier package parent `V` with the
pinned organizer FCIDUMP. Set `P` to S16 dfthcsos, `B5` to the Round 6
R27/B23/C16 post-200-step b5 archive, and `S14` to unchanged Submission
14's archive. Exact input SHA-256 values are in each receipt.
Use a fresh output directory for each arm. NPZ and circuit binaries
are generated, not tracked.

```bash
R="$P/research"
HERE="$R/round9/template"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$HERE:$R/round8/init:$R/round8/budget:$R/round7/joint:$R/round7/architecture:$R/round6/fit:$R/round5/budget:$R/round4/budget:$R/round4/precision:$R/round3/budget:$R/round3/fit:$R:$P:$V"
python "$HERE/early_templates.py" --selftest
for spec in '0 0' '3 0' '7 0' '7 2' '15 2'; do
    read -r mask rank <<<"$spec"
    python "$HERE/early_templates.py" "$S14" "$B5" "$OUT/m$mask-k$rank" --mask "$mask" --rank "$rank"
done
python "$HERE/refit_controls.py" "$S14" "$B5" "$OUT/refit-controls.json"
python "$HERE/dictionary_floors.py" "$S14" "$OUT/floors.json" "$OUT"/m*/diagnostic.npz
python "$HERE/emit_templates.py" "$OUT/m7-k0/diagnostic.npz" "$OUT/check-low3"
python "$HERE/emit_templates.py" "$OUT/m15-k2/diagnostic.npz" "$OUT/check-all"
python "$HERE/adapt_offsets.py" "$S14" "$OUT/m3-k0/diagnostic.npz" "$OUT/adapt-low2.json"
python "$HERE/adapt_offsets.py" "$S14" "$OUT/m7-k0/diagnostic.npz" "$OUT/adapt-low3.json"
```

### Refit window labels against the molecular objective
The matched 32-trial continuation on the low3 K0 word table compared weight
refits alone to molecularly ranked proposals for shared window offsets,
refitting all affected groups. The latter accepted nine moves and lowered
official word E2 from 6.896750 to 6.117421 Ha (−11.30%), holding emitted
DFS T/pass at 1,245 and peak ANGLE Q at 115. The separate low2 pair was
4.891187 versus 4.857954 Ha, still at 1,700 T/pass. See the [low3
receipt](receipts/adapt-low3.json) and [low2 receipt](receipts/adapt-low2.json).
The [pre-adaptation frozen union floor](receipts/dictionary-floors.json)
was 3.490858 Ha for low3, relaxing group/rank/PSD constraints. No chemistry
pass or full score is claimed; exhaustive circuit logs above correspond
to the pre-adaptation fixtures.
