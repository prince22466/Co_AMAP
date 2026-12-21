# Round 6: paired compact shape and exact lookup resource experiments

This is bounded research on the same FeMoCo76o113e molecule, fixed FCIDUMP
and symmetry shifts, using the unchanged official verifier. Submission 14
cost **3,355,599,588.32**. The 30× threshold is **111,853,319.61** and the
two-body chemistry tolerance is **0.020 Ha**. A word-only chemistry result
or static diagnostic lookup count is not a full acceptance.

## Verified outcome

The ten-plane C28/b10/J5 fit passed all **254,464 shots** with the unchanged
verifier: **1,831,370,952.77 = 1.832288× S14**, **0.112% lower cost** than
Round 5. It used **54,436 Toffolis**, **681 scored qubits**, and at most
**126 ANGLE qubits**. Two-body error was **19.861075 mHa**, with 0.138925
mHa of margin. The cost is still **16.37×** above the 30× limit.

[Full verifier receipt](receipts/tenth-official.json) ·
[Frozen input manifest](receipts/tenth-manifest.json) ·
[Exact XOR check](look/tenth-truth.log).

## Matched compact geometry

R27/B23/C16 and R24/B25/C18 each provide 432 nominal channels, while R27
has 621 orbital rows against 600. This comparison tests whether the
R27 geometry offers extra chemistry capacity without breaking the resource
budget. Both arms use the same linked-pair initialization seed, the same
200-step continuous optimizer configuration, and the same 6-bit four-sweep
native word refinement. Rounding the continuous checkpoints to b5/b6/b8
with the same fixed-word refit traces the precision component separately.

To reproduce, hydrate the organizer FCIDUMP and use the exact S14 archive
from the repository. `P` is the Submission 16 DFTHC-SOS directory and `V` is
the competition verifier parent.

```bash
bash "$P/research/round6/fit/run_shape_pair.sh" "$S14" \
    "$P/research/round3/fit" "$P/research/round2/recipe/packed_fit.py" \
    "$P/research/round4/budget/precision_compare.py" "$V" "$OUT" 200
```

All generated NPZ and circuit binaries remain untracked. Code and numerical
receipts are in the experiment directories here.

### Interpretation

The R27 test was motivated by a conditional 1,250 forward ANGLE Toffoli
target, not by an observed lookup count. It had nominally the same number
of channels as R24 and more input orbitals, but its narrower groups lost
under the same 200-step chemistry protocol: continuous E2 was about
0.721 Ha versus 0.608 Ha (18.5% worse). This is a matched result for the
specified initializer and training budget, not an impossibility theorem for
R27. Native-word gate checks are in the paired receipts.

The order of the two start-topology entries is R24 then R27. The unchanged
official E2 scores are separate from approximate training losses, and
illustrative one-body values in diagnostic receipts are not real submission
one-body results. Both arms fail the two-body cap on their own.

A separate controlled test on the prior R24/b6 warm start emphasized
diagonal-containing orbital pairs for the first 90 optimizer steps, then
returned to the unbiased target for the same 90 steps and four native 6-bit
sweeps in every arm. Moderate emphasis slightly improved the final native
word E2 (0.80150 versus 0.80376 Ha). Strong weighting reduced the diagonal
residual early but made the final fit worse (0.80893 Ha). Picking a seed
solely by lower continuous error would have missed the small moderate
native win; none approaches the 0.020 Ha cap.

### Actual lookup measurements

On the R27 post-200-step diagnostic tables, exact compilation used **2,596**
forward Toffolis at b5 and **3,058** at b6 in the best tested J7 geometry,
above the **1,250** target and the λ=52 allowances **1,348** and **1,144**
respectively. The conditional J3 resource model promised room *if* a more
compressible table had been found; the measured tables did not provide it.
A per-bank exact output rebasis passed dirty-XOR, padding, reverse, phase
and workspace tests but made no difference in the best early-table layout.
These are resource measurements on chemistry rejects, not full scores.

A next experiment should make lookup compressibility part of the shape
search, not assume a generic compiler or exact basis change can supply the
missing factor of two to three in lookup cost. Track learned group accuracy
and measured lookup cost independently at every checkpoint.

### Parity-locked two-stage repair of the current lookup leader

The unmodified nine-plane word table could not add a tenth plane in twelve tested
disjoint constrained proposals. Independent two-body and then one-body repairs
under the nine full-plane and twelve partial-bank constraints restored room:
E2 moved from 19.96388 to 19.80176 mHa and E1 from 17.75308 to 8.32455 mHa,
with the exact forward count unchanged. The repaired table can add a tenth
plane (columns 54 and 59) with E1 about 12.56032 and E2 19.86107 mHa.
This is meaningful extra headroom for the high-resource C28 fit, but does
not reduce the rank or address rows of the compact shapes.
[Paired experiment and reproduction](look/COUPLED_REPAIR.md).

The bottleneck is measurable: in these J7/L6 tables every live mixed
lookup matrix is rank 11. The compiler spends six mixed Toffolis per
matrix, in addition to 748 shared cache gates. Reaching 1,250 under that
architecture would require substantially fewer independent mixed terms
across the 308 (b5) or 385 (b6) matrices. Exact physical row permutations
and output basis changes did not help at the cheapest tested layout.
This is evidence about the fitted tables, not a lower bound across
all valid FeMoCo factorizations.
[Exact lookup study](budget/README.md) · [Paired shape study](fit/SHAPE_PAIR.md).
