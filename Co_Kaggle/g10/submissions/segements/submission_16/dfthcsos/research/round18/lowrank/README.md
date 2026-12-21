# Dense shared-cluster polarization frames for fixed FeMoCo

This is a new initialization, independent of the sparse atlas and post hoc
R20 densification. It starts from the original shifted packed-pair target
and keeps only the leading 300 positive eigenmatrices, exactly 20 groups
of 15 channels. The unrestricted positive rank-300 error is 0.016697068 Ha.
That is an oracle on the same target, **not** a grouped or circuit-ready fit.

For the matched baseline, assign contiguous spectral bands into groups.
For the treatment, cluster the channels by cosine similarity of their
orbital densities, using farthest-point seeding and six balanced alternating
assignment/centroid steps; Hungarian assignment gives exactly the same group
capacity as the band baseline. For each group take seven leading directions
from a weighted pooled orbital density. The 28 rank-one row atoms consisting
of seven axes and all normalized pair sums span the complete symmetric
matrix space on that seven-dimensional orbital subspace. Three more
directions mix dominant axes with explicit off-subspace mode responses.
Every real row is normalized before native six-bit angle encoding.

Fit both continuous and native six-bit physical words separately with exactly
four matched alternating cyclic rank-15 PSD refits and the same compressed
matrix objective. The blockwise PSD solve is exact on its current packed-pair
span. The assembled rank and independent unmodified word-kernel E2 are in the
receipts; the fit is not a full official score. Synthetic tests validate
polarization span, capacity-constrained assignment and parity with dense
first-pass PSD updates.

| Group assignment | Continuous E2 (Ha) | Exact b6 E2 (Ha) | b6 numerical assembled rank | Exact J7/Q122 T/pass | J7 projected cost at λeff=52 |
|--|--:|--:|--:|--:|--:|
| Eigenvalue bands | 9.654767606 | 9.679435237 | 261 | 2,970 | 177.099M |
| Balanced density affinity | 5.686086347 | 5.728901153 | 296 | 3,005 | 178.464M |

Affinity helps over the matched bands (40.81% lower native E2), but the dense
shared subspace itself has 5.686 Ha error before any lattice rounding; six-bit
rounding adds only 0.0428 Ha in this treatment. This is strong evidence against
blaming quantization for its chemistry failure. Even though the b6 fit clears
the necessary numerical rank, it is much worse than existing compact spectra,
and both selected lookups are outside their resource envelope. Both emitted
J7 lookup sets pass 90,112 exact dirty/padded XOR and undo applications.

## Reproduce

Use the original hydrated FeMoCo FCIDUMP and unchanged S14 source as in the
[Round 16 native compiler setup](../../round16/general/README.md).
`R17_R20_J8` is the [Round 17 R20 matched-reward J8 atlas archive](../../round17/aspect/README.md);
it supplies only the unchanged first 76 one-body angle words. Add this
directory to PYTHONPATH as needed.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
python test_spectral_frames.py
python spectral_frames.py --source "$S14" --incumbent "$R17_R20_J8" --out "$OUT" --check
python shared_dimension.py "$S14" "$OUT/shared-dimension.json"
```

## Additional continuous-space and compiler checks

The direct spectral projection witness compresses each assigned eigenmatrix
onto its group's pooled subspace, without refitting channels. At seven axes
it keeps only 30.95% of the squared-channel-mass weighting in the affinity
arm (11.77% for bands). At 31 axes affinity keeps 76.24%, still with a 7.105 Ha
witness error; representing the complete symmetric space at that width would
cost 496 rows per group. These are direct projection witnesses, not lower
bounds on reweighted or otherwise-optimized models. See
[shared-dimension sweep](shared-dimension.json).

Native dormant completion on the actual affinity checkpoint found no
improving dormant edits in either J7 or J8 and rechecked all outputs exactly;
the resource bill and E2 remained unchanged. This generalization is therefore
not enough to rescue a broad dense chart. See the [completion receipt](affinity-completion.json)
and reproduce using `python "$R/round16/general/native_completion.py" "$OUT/affinity.npz" "$OUT/affinity-completion" --check`.

[Band receipt](bands.json) · [Affinity receipt](affinity.json) · [Rank oracle](spectrum.json).
