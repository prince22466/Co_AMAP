# Reseed each orbital slot inside its exact lookup constraints

This is a fixed FeMoCo76o113e compact R27/B23/C16, five-bit diagnostic
using the existing tree and unchanged official word evaluator. Start all
arms at the Round 9 adapted low-three-bit budget-feasible archive, same
initial E2 6.117421 Ha. Each slot retains its exact low-three-bit window
label forever: synthesis, chart, addresses, shifts, and cap stay fixed.
No other competitor's archive is used and there is no full score.

For one group, add back its old PSD reconstruction to the full molecular
residual. Use the same deterministic seeded top six positive-aligned Gram
modes in both proposal arms, unpack them into 76×76 symmetric matrices,
collect their leading physical eigenvectors, then append density vectors,
unit axes, and old vectors. Quantize and canonically gauge these proposals.
Project every spin-free unit orbital into the exact legal word set for
each row/address **before** ranking it. This is different from selecting
atoms in a continuous dictionary followed by one lossy window rounding.

Let (f(v)=\mathrm{pack}(vv^T)). Let (V\sqrt{\lambda_+}) be the retained
positive residual subspace with square-root weights. The independent
control ranks each projected row by (|fV\sqrt{\lambda_+}|^2).
The diverse selector greedily ranks the same projected bank by incremental
score in the span orthogonal to its already selected rows, taking one row
per slot. Instead of storing a full pair-space projector, use
(langle f(u),f(v)\rangle=(u^Tv)^2) and grow its orthonormal coefficients
online. One optional arm anchors the 12 incumbent slots with the largest
coefficient row norms; the independent control also removes that common
span. The proxy only selects a proposal. Each method tries the exact
same incumbent PSD block refit; proposal acceptance is by the actual
rank-capped PSD block's unweighted residual gain, not the spectral proxy.

## Matched two-sweep result

| Arm | Exact word E2 (Ha) | Exact DFS T/pass | Frozen relaxed span floor (Ha) | Groups reseeded |
|---|---:|---:|---:|---:|
| Weight-only | 5.967757 | 1,245 | 2.885061 | 0/54 |
| Independent projected slot choices | 5.967757 | 1,245 | 2.885061 | 0/54 |
| Diversity after exact slot projection | **4.425920** | **1,245** | **1.754031** | 47/54 |

Matched independent and diverse arms each screened 211,140 projected
rows, tried exactly one candidate dictionary and one incumbent per group
per sweep, and used equal shape, precision, seeds, and caps. The improved
actual E2 is **25.84% lower** than the same-work independent control.
The fixed-dictionary floor relaxes all grouping/rank/PSD constraints; it
fell **39.20%**, evidence of a better physical span rather than just weight
polishing. Nevertheless even that relaxed floor is far above 0.020 Ha,
and neither certificate is a bound on all possible low-three-bit fits.

The diverse table had peak ANGLE Q115 and scored Q368, same as the
control, with λ=52 illustrative cost proxy 107.889M against 111.853M.
This is not the actual normalization of a valid submission. All eleven
lookup circuits passed all 4,096 dirty XOR and padding basis tests each,
in both directions (90,112 simulated applications), on the two-sweep
diverse table. See [check](exact-check.log).

## Reproduce

Use the unchanged fixed FeMoCo verifier and S14 archive, and use the Round 9
template recipe to generate the adapted low3 archive (SHA pinned in every
receipt). Read `round9/template/EARLY_XOR_TEMPLATES.md` for hydration,
dependencies, and command flags.

```bash
R="$P/research"
HERE="$R/round10/geometry"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$HERE:$R/round9/template:$R/round8/init:$R/round8/budget:$R/round7/joint:$R/round7/architecture:$R/round6/fit:$R/round5/budget:$R/round4/budget:$R/round4/precision:$R/round3/budget:$R/round3/fit:$R:$P:$V"
python "$HERE/address_reseed.py" --test
for arm in weights independent diverse; do
  python "$HERE/address_reseed.py" --source "$S14" --archive "$ADAPTED_LOW3" --out "$OUT" --mode "$arm"
done
python "$R/round9/template/emit_templates.py" "$OUT/diverse/diagnostic.npz" "$OUT/exact"
```

### Common-anchor control
Run the two proposal arms again with `--keep 12`. The independent
anchor reaches **5.905132 Ha**, whereas diversity after removing the same
anchor span reaches **4.598696 Ha**, both at 1,245 T/pass. The best
unanchored run remains lower. The retained physical dictionary is too
restrictive in this fixture; allowing fresh buckets explains part of the
gain beyond merely avoiding duplicate replacement rows. The [synthetic
check](test.log) compares the anchored rank-one kernel computations with
an explicit packed-pair projector.

### Four more sweeps from the two-sweep diverse checkpoint
The weight-only control reaches **4.292389 Ha**; diversity reaches
**4.012135 Ha** (6.53% lower than that continuation control), with a
**1.561139 Ha** relaxed frozen-span floor and the same exact **1,245**
T/pass, peak ANGLE Q115 and scored Q368. This retains a cumulative
34.41% chemistry improvement over Round 9's 6.117421 Ha without changing
lookup cost or the fixed bit-plane labels. Diminishing improvements
per sweep do not indicate chemistry acceptance: 4.012135 Ha is still
over 200× the 0.020 Ha E2 gate. The updated table passed a fresh
[90,112 simulated application check](further-exact-check.log).

```bash
for arm in weights diverse; do
  python "$HERE/address_reseed.py" --source "$S14" --archive "$OUT/diverse/diagnostic.npz" \
      --out "$OUT/further" --mode "$arm" --sweeps 4 --seed 10533
done
python "$R/round9/template/emit_templates.py" "$OUT/further/diverse/diagnostic.npz" "$OUT/exact-further"
```

On the first identical-residual group, independent per-slot ranking chose
the *same* physical projector for every address (23 rows of rank 1).
The diversity-aware selector chose 23 independent projectors and raised
the group's exact candidate PSD gain from 0.42444 to 14.59351 Ha².
This [diagnostic](receipts/first-group.json) is on proposals before the
incumbent acceptance test; it explains why post-projection diversity
matters even when high-performing individual rows are available.
To repeat: `python "$HERE/first_group.py" "$S14" "$ADAPTED_LOW3" "$OUT/group.json"`.
