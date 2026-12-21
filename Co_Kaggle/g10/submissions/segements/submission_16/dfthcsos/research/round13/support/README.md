# Round 13: b5 rank-C12 orbital reseeding with address-local inactive branches

Use the original fixed FeMoCo data, shifts, tree and official word evaluator.
This is a numerical and emitted-circuit diagnostic, not a fully verified score.
R12's finite-polished, inactive-completed (R=27,B=23,C=16) table starts at
**3.114344 Ha** and 1,007 forward T/pass (J9). All arms start from its
**same C12 singular truncation** of the packed physical factor, and use the
same low-three-bit address templates. Weight-only retains the input two-body
words. Every orbital arm screens the same 13-mode, 5-atom banks and all 23
slots per group. Every accepted change must beat the matched C12 exact
local PSD refit on the group-removed residual.

| Arm | Proposal selection and word handling |
|---|---|
| Weights | C12 PSD coefficient refits only. |
| Stock | Exact Frobenius-marginal sketch selection for proposed rows, no copying of existing inactive two-body high words. |
| Carry | Same chemistry ranking; when a candidate's rotation is symbolically inactive, copy its incumbent high branch. This does not change the decoded proposed vector (up to trig roundoff), but can preserve useful cancellation in the existing lookup. |
| Support (gamma) | Carry plus a heuristic discount (exp[-gamma(d+l)/32]) on the spectral marginal, for (d) forced high-word changes and (l) previously inactive rotations reactivated. This is a soft feature preference, not an exact gate count. |
| Rank-support | Same (gamma=0.25) support arm; after selecting C12 independent rows, restrict the marginal to the best 12-dimensional subspace of the selected PSD spectral sketch. |

The retained-subspace gain uses (A=Z^TZ), where (Z) is the
selected orthogonal coordinates in the positive spectral sketch.
For incoming coordinate (v), within the fixed top-C eigenspace
with eigenvalues (lambda_i) it is
(2sum_ilambda_i (v^T q_i)^2 + [sum_i(v^Tq_i)^2]^2).
This is a search surrogate, not a rank-C guarantee for the selected rows;
the acceptance test uses the exact current grouped rank-C PSD problem.

Independent symbolic zero tracking prevents changing active rotations.
All flavors preserve low three bits exactly after one-body diagnostic
regeneration; the common one-body policy also carries incumbent high words
only on newly proven inactive rotations. Assets hash input/target/output.
Final J7 stock and J9 quotient circuits are actually emitted and counted;
the quote at assumed λ=52 is only a resource scenario.

## Reproduce

Use the original S14 and hydrated verifier package/FCIDUMP, with the
same PYTHONPATH as the [R12 inactive-completion work](../../round12/frontier/README.md).
Add R10 geometry/arch, R11 orbital, R12 rank and R9 template directories.
Set `SEED` to (R12) finite-completion8's `diagnostic.npz`:
```bash
A="$P/research/round13/support/support_reseed.py"
python "$A" --test
for arm in weights stock carry support rank-support; do
  bias=1.5
  [ "$arm" = rank-support ] && bias=.25
  python "$A" --source "$S14" --archive "$SEED" --out "$OUT/$arm" --arm "$arm" --bias "$bias"
done
for bias in .25 .55; do
  python "$A" --source "$S14" --archive "$SEED" --out "$OUT/support-$bias" --arm support --bias "$bias"
done
```

All defaults fix two C12 sweeps and seed 61317.

Run the same R12 inactive-word completion for **all** arms, including the
weight-only and stock controls, before judging the exact resource tradeoff.
This makes no active word changes. The stock and carry variants can end
in different completion basins even though their measured physical E2 is
identical. Use a fresh output directory for each arm.

```bash
F="$P/research/round12/frontier/dead_branch_completion.py"
for arm in weights stock carry support support-.25 support-.55 rank-support; do
  python "$F" "$OUT/$arm/diagnostic.npz" "$OUT/$arm-completed" --sweeps 8 --check \
    > "$OUT/$arm-completed.log"
done
python "$P/research/round13/support/pack_results.py" "$OUT" "$OUT/receipts"
```

## Actual results

| Arm | Exact E2 (Ha), unchanged by completion | Direct J9 T/pass | Best completed J9 T/pass | Completed λ=52 C12 proxy |
|---|---:|---:|---:|---:|
| Weights | 3.098445842 | 1,007 | 1,007 | 96.020M |
| Stock | 3.078033516 | 1,099 | 1,007 | 96.020M |
| Carry | 3.078033516 | 1,094 | 1,015 | 96.334M |
| Support γ=1.5 | 3.096602596 | 1,011 | 1,007 | 96.020M |
| Support γ=0.25 | 3.075711320 | 1,043 | **1,007** | 96.020M |
| Support γ=0.55 | 3.076838334 | 1,034 | **1,006** | 95.980M |
| Rank-support γ=0.25 | **3.074831269** | 1,043 | 1,009 | 96.098M |

All completed variants use peak lookup Q125 and scored Q378 in the proxy,
and each passed **73,728** exhaustive dirty-word XOR/undo/padding applications
within the pinned check fixture (nine circuits ×4096 inputs ×2).
Every orbital arm screened **211,140** row proposals. The mild support
penalties substantially reduce **temporary** loss of lookup compression,
from 92 extra T/pass in stock to 36 or 27, respectively. After giving stock
the same completion process, the residual advantage is small. At identical
completed cost, γ=0.25 improves E2 **0.734%** over weights but only **0.075%**
over stock. The explicit rank-12 variant buys another **0.029% E2** versus
γ=0.25 for +2 T/pass. γ=1.5 largely prevents useful changes. This is a
controlled tradeoff, not evidence that the C12 candidate is viable: the
best E2 is still about **154×** above the 0.020 Ha gate. No full score.

[Matched compact receipts](receipts/matched.json) ·
[γ=0.25 exact check](receipts/support-.25-exact.log) ·
[rank-support exact check](receipts/rank-support-exact.log).
