# Round 29: dense physical rays with reusable orbital-island programs

Fixed original FeMoCo only. Submission 14 target input SHA-256
`14d5cc25eb3bf82a9ccb87c811db28d127bef6d28697dd190dc1e875de3bfe69`.
This is a fresh compact R20×31×15 b5 experiment (not a modification of
the R27 1.449926-Ha compact chart). Verifier and both 0.020 Ha word
accuracy thresholds are unchanged. Neither arm is a scored submission.

## Controlled experiment

Build a balanced Givens chart over nine eight-orbital islands and one
four-orbital island. Island membership uses the FeMoCo target's actual
pair-coordinate row energies and weak similarity of diagonal response
profiles. Internal island programs are finite, short patterns: coordinate
axes, Walsh rows, or plus/minus pair mixes in either basis. The mixed arm
projects each proposed physical eigenray onto those local codebooks; it
combines selected island programs with signed amplitudes on the upper
tree. Multiple islands remain coherent within one ray, so it is not the
eight-label local clique ruled out previously. Neighboring proposed rays
can overlap different subsets of islands. This is a fixed molecular
dictionary and not a change to the verifier interface.

The plain arm uses the same tree and uncompressed eigenrays. Both use
the same R/B/C, bit depth, groupwise Krylov starts, four choices per
group, exact rank-15 positive block-coefficient fit, and four matched
global coefficient sweeps. Their residuals can differ during the
pursuit, as earlier word choices differ. Each reported E1/E2 is computed
on the final decoded words by the actual competition metrics code.
Native offsets are set to W=0 for both; they are not candidate
normalizations. No unchecked approximation is treated as an exact word.

| Measurement | Plain residual rays | Coupled Walsh islands |
|---|---:|---:|
| Exact E2 (Ha) | 3.263933791 | 3.642980447 |
| Relaxed fixed union row-span lower bound (Ha) | 0.841472765 | 1.181794761 |
| E1 (Ha), both diagnostic W=0 | 18.149941337 | 18.149941337 |
| Active two-body angle entries | 40,480 | 20,015 |
| Distinct active internal programs summed over islands | 5,587 | 1,346 |
| Physical rays with at least 16 populated orbital labels | 509 | 91 |
| Maximum physical ray support | 76 | 28 |
| Exact ANGLE T/pass | 2,909 | 2,303 |
| Peak ANGLE Q / scored Q | 120 / 373 | 120 / 373 |
| λ cap for 111.853M | 34.6276 | 40.2625 |

Each emitted circuit family passed **81,920 exact checks** at J8/L6/K0:
all valid and padded addresses, random dirty word registers, exact XOR,
unchanged address, clean scratch, no phase defect, and undo. Official
resource API and static counts agree. The mixed route saves **20.83% of
ANGLE T/pass**, but the best tested layout still requires λ≤40.263 for
30×, below the prior FeMoCo resource-envelope bound of 46.786. This
rejects these emitted layouts at 30× even before considering their
chemistry. No claim is made about every possible compilation. At λ=52
the same mixed layout would cost 144.461M (not a measured score). Using
the *unoptimized diagnostic* normalization yields a rejected 3.613B cost;
neither arm is inside the 691.621M round ceiling at its measured λ.

The smaller program count translates to a real circuit saving, but
chemistry worsens by 11.6%. Further fixed-word coefficient optimization
cannot put this exact geometry at the chemistry floor: even an
unrestricted fit on its relaxed global word span has a 1.181795 Ha
lower bound. It is not a bound for denser b5, better coupled island
codebooks, or alternative trees. Stop this particular codebook
construction rather than spend more sweeps. If revisiting shared
programs later, start from accurate geometry and measure span
retention before paying for compilation.

## Reproduce

Use the identical Submission 14 input and existing official verifier,
Kickmix, `quantized_pursuit`, and the Round 28 `pair_geometry_price.py`
compiler census. Set one native thread per runtime and use unused
output directories.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
python test_walsh_islands.py
python walsh_islands.py "$S14" numeric
python ../../round28/compact/pair_geometry_price.py numeric prices \
  --emit plain-R20-b5 islands-R20-b5
```

[Decoded chemistry and proposal receipts](decoded-chemistry.json) ·
[Exact resource recipes and checks](exact-resources.json) ·
[Compiler replay log](exact-resources.log).
