# Second swarm round: compact FeMoCo factorization

**30× remains unmet.** Submission 14 is still the 1× comparator:
3,355,599,588.32 local DFTHC-SOS cost, so the 30× requirement is
111,853,319.61 or lower. These are verifier costs, not wall-clock speed.
No public submission was made, and no verifier or fixed Hamiltonian was changed.

## What passed the full local verifier

The **best arm now reduces R from 65 to 64 at the same 11-bit precision
and C=28**. A merge with an explicit SOS-gap objective plus global
off-axis coefficient polishing passed the molecular gates. Recompiling the
exact angle oracle gave **0.06175% lower cost** than the first-round best,
a real but small gain. The independent R65 offset-only retune kept
the two-body operators unchanged and gave **0.0400%** lower cost.
All rows below used the official default 64 shots per address.

| Arm | Cost | Ratio vs S14 | Verification |
|---|---:|---:|---|
| First-round R65/B60/C28, 11 bit | 2,012,636,802.54 | 1.667265× | 254,464 shots |
| Native offset scale, same R/B/C/precision | 2,012,442,440.52 | 1.667426× | [254,464 shots](receipts/offset_official.json) |
| Convex native offset refit, same R/B/C/precision | 2,011,831,420.14 | 1.667933× | [254,464 shots](receipts/offset_convex_official.json) |
| Warm merge R64/B60/C60, 12 bit | 2,465,426,694.95 | 1.361× | [250,624 shots](receipts/r64-c60-official.json) |
| Warm merge R64/B60/C30, 12 bit | 2,424,492,889.12 | 1.384× | [250,624 shots](receipts/r64-c30-official.json) |
| Warm merge R64/B60/C28, 11 bit (first pass) | 2,047,913,580.12 | 1.639× | [250,624 shots](receipts/r64-c28-b11-official.json) |
| Gap-aware R64/B60/C28 + global polish, 11 bit | **2,011,393,939.34** | **1.668296×** | [250,624 shots](receipts/r64-c28-gap-aware-official.json) |

The first three R64 arms pass but do not beat the first-round result.
The final gap-aware arm scores **62,413 Toffolis**, **663 qubits**, and
**19.6469 mHa** two-body error. The separate offset-only R65 retune kept the previous best's 62,480 Toffolis and 664 score qubits;
effective normalization fell from 48.51280 to 48.49338. E_gap moved from
3.98541 to 3.98149 Ha, above the 3.914898 Ha floor.

## Where the compact fits failed

- **Fit a smaller model from the official integrals.** The
  [original packed-Gram optimizer](recipe/RECIPE.md) reduced the R12/B48/C28
  two-body error to 243.45 mHa and the R16/B24/C19 arm to 1,341.40 mHa.
  A separate clustered initialization plus refinement reached **127.19 mHa**
  at R32/B76/C10. That is the strongest fresh compact fit tested, still
  6.36× over the 20 mHa gate before generating any circuits. An independently
  initialized wide R344/B76/C1 positive control did pass the numerical
  gates at 13 bits, but had a 324.30M zero-lookup score floor at its measured
  normalization. [Initializer and controls](initializer/README.md).
- **Warm-merge existing blocks.** The R65→R64 merge initially scored
  21.26 mHa after 75 refinement iterations, then reached 19.57 mHa after a
  longer fit and quantized polish. Trying many merges at once, R33/B88/C45,
  reached 183.03 mHa after one exact block-coordinate sweep. Its 12-bit
  geometry also misses the score even with free lookups. [12-bit replay](warm/README.md) · [merge algorithms and 11-bit replay](warm/MERGE.md).
- **Round to 7 bits and refit only coefficients.** For the two tested
  fixed sets of rounded projectors, numerical PSD-cone certificates put
  the two-body error above **21.28 mHa** (original tree) and **110.26 mHa**
  (weighted Huffman), even after relaxing offsets and rank constraints.
  This excludes those fixed projectors, **not** trained 7-bit projectors.
  [Certificate and tests](precision/FIXED_PROJECTORS.md).
- **Cheap sparse or diagonal orbital vectors.** A two-sided omitted-row
  bound requires covering **2,612 of 2,850** off-diagonal orbital pairs.
  Vectors with at most three nonzero orbitals can each cover at most
  three pairs, so a fit made *only* of such vectors needs at least **871**
  basis rows. The selected 3-bit sparse dictionary was too wide. Moving
  leading almost-diagonal modes into diagonal-only channels also failed:
  dropping off-diagonal couplings from the top 22 modes left the
  two-body error at about **1.743 Ha** even though those modes carry
  approximately 92.7% of the diagonal trace in the tested rank truncation.
  [Coverage proof](receipts/coverage_bound.json) ·
  [diagonal split](receipts/diagonal_split.json).
- **Resource feasibility after the fit.** A new frozen numerical witness
  excludes B≤9; at **B=10**, it requires `R × min(B,C) ≥ 1171`,
  hence R≥118. At B≥11 it does not imply the same bound. Separately, both
  R10/B40/C32 and R16/B36/C20 fail the **8-bit-and-higher** score screen
  even with free lookup, because a larger state-prep block can increase
  temporary workspace. R16/B20/C20 has budget room at 7–8 bits, but
  sampled lookup tables miss it and no such chemistry fit passed.
  [Frontier, witness, and validation](frontier/FRONTIER.md).
- **Exact alternative lookup.** Measured-copy and banked lookups both
  passed exact logical checks on the same small, *chemically ineligible*
  8-bit fixture. Measured copy took 3,469 Toffolis per forward pass;
  banked took 3,107. Exact gauge-induced duplicate output bits reduced
  this to 2,827 with the latter compiler. No fixture score is a valid
  submission. [Lookup sensitivity](angle/RESUME_ANGLE.md).

## Reproduce the small improvement

Use the main README's official package setup, the previous best rebuilt
directory `BEST`, the unchanged Submission 14 directory `S14`, the
Submission 16 source directory `P16`, and a fresh `TMP`. Add
`$P16:$P16/research` to `PYTHONPATH` for the experiment modules. Keeping one
BLAS thread helps reproduce timings, not bit-identical floating-point fits.

```bash
W=$P16/research/round2/warm
python "$W/make_target.py" "$S14/submission.npz" "$TMP/packed.npz"
python "$W/retune_h1.py" "$BEST/submission.npz" "$TMP/packed.npz" \
  "$TMP/retuned.npz" --bits 11 --target-gap 3.94
```

The retune uses the fixed published integrals and symmetry terms. It moves
only native offsets and updates the one-body angle rows. Then apply the
same exact sign gauge and three-word banked compiler to the new archive:

```bash
python "$P16/research/angle_gauge.py" "$TMP/retuned.npz" "$TMP/gauged.npz" --bits 11
python "$P16/banked_anf.py" "$TMP/gauged.npz" "$TMP/compiled" \
  --brot 11 --batch-size 3 --low-width 6 --bank-bits 2 --compress-output
python -m dfthcsos.verify "$TMP/compiled" > "$TMP/official.json"
```

## Next design worth testing

Fit a resource-budgeted shape such as R16/B20/C20 **jointly** against the
fixed chemistry target and the angle word representation. Use native
projectors trained at or toward the required precision rather than
rounding a wide 12-bit fit at the end. Include an exact compiler budget
during screening. A shape is not a candidate until it passes the
chemical gates and full scorer with the same baseline. The finite
screen and support certificates do not prove 30× impossible.
