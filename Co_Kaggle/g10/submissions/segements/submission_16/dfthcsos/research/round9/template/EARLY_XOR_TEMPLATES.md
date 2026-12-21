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

## Co-fitting labels in the FeMoCo objective

Next, keep the low three bitplanes high-only but search 32 common
high-window offset proposals. The unmodified group objective supplies
word gradients for screening; changing one offset affects two to four
groups at once. Accept a move only after rebuilding the actual changed
orbitals, refitting each affected group's local PSD coefficients and
confirming lower total E2. Give the weight-only control the same
screened trials but leave its labels unchanged. Nine label moves
reduce E2 from **6.896750 to 6.117421 Ha** relative to the weight-only
control, an **11.30% reduction at identical 1,245 forward T/Q115**.
The adapted low-three artifact also passed dirty-XOR semantics on all
11 circuits × 4,096 inputs × 2 applications. The low-two counterpart
is 4.891187 versus 4.857954 Ha at 1,700 T,
still over the resource budget. Neither is close to acceptance.

Adding XOR expressivity does not guarantee better chemistry: the
basis and window labels are selected by Hamming distortion of the
source, not by optimizing the molecular Gram objective. At low three
bits K2 worsens both measured metrics compared to K0. The best
pre-adaptation budget arm's frozen dictionary has a **3.490858 Ha**
signed, grouping-free/rank-free coefficient-relaxation floor, compared
with R8's **8.958034 Ha** floor on a different budget-passing dictionary.
The adapted frozen dictionary lowers that floor to **2.885061 Ha**.
This isolates the remaining problem: fixed-dictionary weight tuning
alone cannot fix it; label changes alter the span while preserving
lookup cost. It is not a bound for the whole family.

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
python "$HERE/adapt_offsets.py" "$S14" "$OUT/m7-k0/diagnostic.npz" "$OUT/adapt-low3.json" --archive "$OUT/adapted-low3.npz"
python "$HERE/emit_templates.py" "$OUT/adapted-low3.npz" "$OUT/check-adapt"
python "$HERE/dictionary_floors.py" "$S14" "$OUT/adapted-floor.json" "$OUT/adapted-low3.npz"
```
