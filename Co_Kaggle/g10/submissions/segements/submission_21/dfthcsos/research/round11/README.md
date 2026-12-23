# Round 11 — native seven-bit training and the normalization limit

**Best verified score remains 13.063731919×.** All experiments here
were research diagnostics rather than valid official candidates.

## Three key findings

1. [Native straight-through training](ste/QUANTIZED_TRAINING.md): compact
   (18,63,23) angles trained in the actual seven-bit forward model
   lowered achieved grouped PSD two-body error by 46.86% and 36.77%
   against matched frozen-angle controls. Final best errors were
   561.56 and 499.06 mHa, far from 20 mHa. Their unrestricted refit
   floors also exceeded the threshold.
2. [Discrete channel compression](discrete/README.md): 44-channel
   native training reached 20.4013 mHa versus 20.5503 mHa for the
   matched frozen-word fit, but the same quotient compilation family
   increased lookup Toffolis per pass from 4,280 to 4,918. The tested
   cheaper selector-tied perturbations did not improve chemistry.
   This favors explicit circuit cost constraints during the search.
3. [Target-wide normalization floor](normalization/NORMALIZATION.md):
   given the fixed FeMoCo target, shifts and mandatory SOS gap,
   every accepted fit has λ_eff > 46.78617959. The verified anchor
   already has λ_eff 46.86209255. Even an ideal normalization at
   fixed circuit resources would save less than 0.162% and give
   less than 13.08493×. The 15× goal therefore requires substantial
   Toffoli and/or qubit reductions, not just normalization tuning.
   At current shape, width and heuristic cost, it requires at most
   2,692 lookup Toffolis per pass even under that optimistic bound.

The bound was independently rerun against the pinned official data and
the Round 04 receipt, matching the JSON. It is specific to the official
FeMoCo formulas. No new candidate score, Kaggle upload, or modifications
to supplied inputs or verifier were made.

Independent follow-up checks: the target-only STE full-tensor audit agreed
within 3e-16 Ha, and the 225-sweep discrete frozen/edited lookup control
reproduced the JSON exactly. Additional receipts are included.
